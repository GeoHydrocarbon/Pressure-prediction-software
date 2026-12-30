"""Desktop workstation composition. Computation stays in the existing panels."""
from pathlib import Path
import json
from PySide6.QtCore import Qt, QTimer, QUrl, QSize,QItemSelectionModel
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,
    QTabWidget,QDockWidget,QTreeWidget,QTreeWidgetItem,QStackedWidget,QScrollArea,
    QProgressBar,QToolBar,QToolButton,QStyle,QSizePolicy,QMenu,QMessageBox,QBoxLayout,QFormLayout,QDialog,QDialogButtonBox,QAbstractItemView,QFileDialog,QLineEdit,QSpinBox,QComboBox,QInputDialog)
from .modules.catalog import MODULES, PAGE_INDEX, module_for_page, resolve_data_tab, resolve_page


class DocumentTabs(QTabWidget):
    TITLES=['井曲线','模型训练','时深关系','井预测与验证','成果图表','三维地震预测','地震切片','传统压力预测','岩石物理建模','1D盆地模拟']
    def __init__(self):
        super().__init__();self.setObjectName('documents');self.setDocumentMode(True)
        self.setUsesScrollButtons(True);self.setMinimumSize(0,0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
    def addWidget(self,widget):
        index=self.addTab(widget,self.TITLES[self.count()])
        module=module_for_page(index)
        if module:self.setTabToolTip(index,module.title+'模块 · '+self.TITLES[index])
        return index


class ParameterColumns(QWidget):
    """Two parameter groups share a row on wide screens and stack on small ones."""
    def __init__(self,first,second,first_stretch=1,second_stretch=1):
        super().__init__();self.row=QHBoxLayout(self);self.row.setContentsMargins(0,0,0,0);self.row.setSpacing(10)
        first.setMinimumWidth(0);second.setMinimumWidth(0)
        self.row.addWidget(first,first_stretch,Qt.AlignmentFlag.AlignTop);self.row.addWidget(second,second_stretch,Qt.AlignmentFlag.AlignTop)
        self.setMinimumWidth(0)
    def resizeEvent(self,event):
        self.row.setDirection(QBoxLayout.Direction.LeftToRight if self.width()>=720 else QBoxLayout.Direction.TopToBottom)
        super().resizeEvent(event)


def vertical_controls(widget):
    """Reflow action rows inside a narrow dock, preserving controls and signals."""
    for layout in widget.findChildren(QHBoxLayout):
        if layout.property('keepHorizontal'):continue
        layout.setDirection(QBoxLayout.Direction.TopToBottom)
        layout.setSpacing(6)
        for i in range(layout.count()):layout.setStretch(i,0)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    for layout in widget.findChildren(QVBoxLayout):layout.setAlignment(Qt.AlignmentFlag.AlignTop)
    for form in widget.findChildren(QFormLayout):
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    for tab in widget.findChildren(QTabWidget):
        tab.setUsesScrollButtons(True)
        tab.tabBar().setExpanding(False)
    for label in widget.findChildren(QLabel):label.setWordWrap(True)
    for child in widget.findChildren(QWidget):
        if child.minimumWidth()>160:child.setMinimumWidth(0)


class WorkstationShell:
    def __init__(self,window):
        self.w=window;self.results=[];self.signature=None;self.parameter_user_visible=True
        self.extra_volumes=[];self.map_signature=None;self.saved_map_state={};self.model_aliases={};self.time_depth_relations=[]
        self.well_seismic_state={}
        self.plane_attributes=[];self.section_views=[]
        for panel in (window.train_files,window.well_prediction.log_files,window.well_prediction.point_files):
            panel.list.setMaximumHeight(135)
        self.project_key=str(window.project.path.resolve())
        from .well_library_ui import CurveViewer
        window.pages.blockSignals(True)
        self.data_host=window.pages.widget(0);window.pages.removeTab(0);self.data_host.setParent(window);self.data_host.hide()
        self.curve_viewer=CurveViewer(window);window.pages.insertTab(0,self.curve_viewer,'井曲线')
        window.pages.setCurrentIndex(0);window.pages.blockSignals(False)
        self.data_dialog=QDialog(window);self.data_dialog.setWindowTitle('地震与层位数据属性');self.data_dialog.resize(800,700)
        dialog_layout=QVBoxLayout(self.data_dialog);dialog_layout.addWidget(window.data_tabs)
        window.data_tabs.setTabVisible(0,False)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.data_dialog.hide);dialog_layout.addWidget(buttons)
        from .ui_style import WindowBoundsGuard
        self.data_dialog.screen_guard=WindowBoundsGuard(self.data_dialog)
        # Keep task routing indices stable, while moving the complete editor
        # out of the document area into the project object's properties dialog.
        time_depth_slot=window.pages.widget(2);content=time_depth_slot.takeWidget()
        window.pages.setTabVisible(2,False)
        self.time_depth_dialog=QDialog(window);self.time_depth_dialog.setWindowTitle('项目时深关系');self.time_depth_dialog.resize(650,560)
        td_layout=QVBoxLayout(self.time_depth_dialog);td_scroll=QScrollArea();td_scroll.setWidgetResizable(True);td_scroll.setWidget(content);td_layout.addWidget(td_scroll,1)
        content.layout().removeWidget(window.td_check_button)
        td_footer=QHBoxLayout();td_footer.addWidget(window.td_check_button);td_footer.addStretch()
        td_close=QPushButton('关闭');td_close.clicked.connect(self.time_depth_dialog.hide);td_footer.addWidget(td_close);td_layout.addLayout(td_footer)
        self.time_depth_dialog.screen_guard=WindowBoundsGuard(self.time_depth_dialog)
        window.setCentralWidget(window.pages)
        window.setDockOptions(window.DockOption.AllowTabbedDocks | window.DockOption.AllowNestedDocks)
        self.project_dock=self.dock('项目对象','projectObjects',Qt.DockWidgetArea.LeftDockWidgetArea)
        from .project_drag import ProjectTree
        self.tree=ProjectTree(window);self.tree.setHeaderHidden(True);self.tree.setIndentation(16)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setMinimumWidth(150);self.tree.setUniformRowHeights(True)
        self.tree.itemClicked.connect(self.on_tree_item_clicked)
        self.tree.itemDoubleClicked.connect(self.open_item)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        tree_host=QWidget();tree_layout=QVBoxLayout(tree_host);tree_layout.setContentsMargins(4,4,4,4);tree_layout.setSpacing(4)
        self.tree_search=QLineEdit();self.tree_search.setObjectName('projectTreeSearch')
        self.tree_search.setPlaceholderText('筛选井 / 曲线 / 层位 / 成果… (Ctrl+F)')
        self.tree_search.setClearButtonEnabled(True)
        self.tree_search.textChanged.connect(self.filter_tree)
        tree_layout.addWidget(self.tree_search);tree_layout.addWidget(self.tree,1)
        self.project_dock.setWidget(tree_host)
        self.parameter_dock=self.dock('显示参数','displayParameters',Qt.DockWidgetArea.RightDockWidgetArea)
        self.parameters=QStackedWidget();self.parameters.setMinimumSize(0,0)
        self.parameters.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        self.parameter_dock.setWidget(self.parameters)
        self.install_plot_parameters()
        # Balanced two-column training layout:
        # Top row: Left = wells/features/target card; Right = algorithm hyperparameters card (matched heights).
        # Full-width below: collapsible Eaton physics card (1 row collapsed, 2-row 4-col grid expanded) + optional refit.
        left_card=window.library.training_card
        alg_card,phys_card=window.training_algorithm_card,window.training_physics_card
        training_layout=left_card.parentWidget().layout();position=training_layout.indexOf(left_card)
        training_layout.removeWidget(left_card);training_layout.removeWidget(alg_card)
        training_layout.insertWidget(position,ParameterColumns(left_card,alg_card,first_stretch=11,second_stretch=9))
        self.task_dock=self.dock('任务与日志','taskLog',Qt.DockWidgetArea.BottomDockWidgetArea)
        task=QWidget();layout=QVBoxLayout(task);layout.setProperty('preserveMargins',True);layout.setContentsMargins(8,4,8,4);layout.setSpacing(4)
        row=QHBoxLayout();window.progress=QProgressBar();window.progress.setRange(0,100);window.progress.setValue(0)
        row.addWidget(window.progress,1)
        self.log_toggle_btn=QPushButton('展开日志');self.log_toggle_btn.setCheckable(True);self.log_toggle_btn.setChecked(False)
        self.log_toggle_btn.toggled.connect(self.set_task_log_expanded)
        row.addWidget(self.log_toggle_btn)
        window.cancel_button=QPushButton('取消任务');window.cancel_button.setEnabled(False)
        window.cancel_button.clicked.connect(window.cancel_task);row.addWidget(window.cancel_button);layout.addLayout(row)
        window.log.setMinimumHeight(90);window.log.hide();layout.addWidget(window.log,1);self.task_dock.setWidget(task)
        self.task_dock.setMaximumHeight(64)
        window.status=QLabel('就绪');window.status.setObjectName('statusMessage');window.status.setMinimumWidth(0)
        window.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred);window.statusBar().addWidget(window.status,1)
        window.project_label=QLabel(window.project.path.name);window.project_label.setObjectName('projectPath');window.project_label.setToolTip(str(window.project.path))
        window.statusBar().addPermanentWidget(window.project_label)
        from .workspace_views import WorkspaceViews
        self.workspace=WorkspaceViews(self)
        self.curve_viewer.enable_project_drop()
        self.view_save_timer=QTimer(window);self.view_save_timer.setSingleShot(True);self.view_save_timer.setInterval(800);self.view_save_timer.timeout.connect(self.save_view_state)
        self.update_worker=None;self._manual_update_check=False
        for choice,edit in ((window.well_model_choice,window.bundle_path),(window.seismic_model_choice,window.seismic_bundle)):
            choice.currentIndexChanged.connect(lambda index,c=choice,e=edit:e.setText(c.currentData() or '') if index >= 0 else None)
            edit.textChanged.connect(self.refresh_model_choices)
        self.build_menus()
        window.pages.currentChanged.connect(self.page_changed)
        self.parameter_dock.visibilityChanged.connect(self.parameter_visibility)
        self.timer=QTimer(window);self.timer.setInterval(700);self.timer.timeout.connect(self.refresh_tree);self.timer.start()
        window.resize(1440,940)
        self.reset_layout();self.refresh_tree();self.page_changed(window.pages.currentIndex())
        QTimer.singleShot(2500,self.maybe_auto_check_updates)

    def set_task_log_expanded(self, expanded: bool):
        expanded = bool(expanded)
        self.w.log.setVisible(expanded)
        self.task_dock.setMaximumHeight(16777215 if expanded else 64)
        if hasattr(self, 'log_toggle_btn'):
            self.log_toggle_btn.blockSignals(True)
            self.log_toggle_btn.setChecked(expanded)
            self.log_toggle_btn.setText('收起日志' if expanded else '展开日志')
            self.log_toggle_btn.blockSignals(False)

    def dock(self,title,name,area):
        dock=QDockWidget(title,self.w);dock.setObjectName(name)
        # Keep panels docked so closing or dragging never strands controls off-screen.
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumSize(0,0);self.w.addDockWidget(area,dock);return dock

    def install_plot_parameters(self):
        w=self.w
        scroll=w.slices.settings_scroll;w.slices.page_content_layout.removeWidget(scroll)
        scroll.setMinimumHeight(0);scroll.setMaximumHeight(16777215)
        w.slices.control_tabs.currentChanged.disconnect(w.slices.update_settings_height)
        vertical_controls(scroll.widget());self.parameters.addWidget(scroll)
        w.charts.layout().removeWidget(w.charts.settings_card)
        vertical_controls(w.charts.settings_card)
        chart_scroll=QScrollArea();chart_scroll.setWidgetResizable(True);chart_scroll.setWidget(w.charts.settings_card)
        self.parameters.addWidget(chart_scroll)
        # Headings are supplied by the document tab; keep plots close to their toolbar.
        for panel in (w.charts,w.slices):
            for label in panel.findChildren(QLabel):
                if label.objectName()=='heading':label.hide()
        self.parameter_pages={6:0,4:1}

    def action(self,menu,text,callback,shortcut=None,icon=None,guard=False):
        act=QAction(text,self.w)
        if shortcut:act.setShortcut(shortcut)
        if icon is not None:act.setIcon(self.w.style().standardIcon(icon))
        act.triggered.connect(lambda checked=False:callback());menu.addAction(act)
        if guard:self.w.actions.append(act)
        return act

    def show_page(self,target,tab=None):
        index=resolve_page(target)
        tab_index=resolve_data_tab(tab)
        if index==PAGE_INDEX['time_depth']:self.open_time_depth();return
        if index==PAGE_INDEX['well_curves'] and tab_index in (1,2):
            self.w.data_tabs.setCurrentIndex(tab_index);self.data_dialog.show();self.data_dialog.raise_()
            return
        self.w.nav.setCurrentRow(index)
        self.w.pages.setCurrentIndex(index)
        self.workspace.show_page(index)
        if tab_index is not None:self.w.data_tabs.setCurrentIndex(tab_index)

    def open_time_depth(self,method=None):
        self.editing_time_depth_id=None
        if method is not None:self.w.td_method.setCurrentText(method)
        self.time_depth_dialog.show();self.time_depth_dialog.raise_();self.time_depth_dialog.activateWindow()

    def load_time_depth(self):
        self.capture_time_depth()
        self.open_time_depth('table')
        self.w.status.setText('请在时深关系界面中选择时深表文件，核对单位和单/双程时间后保存检查。')
        self.signature=None;self.refresh_tree()

    def remember_time_depth(self,config):
        from .time_depth_library import relation
        entry=relation(self.w.project,config)
        if not any(r['id']==entry['id'] for r in self.time_depth_relations):self.time_depth_relations.append(entry)
        self.w.refresh_seismic_time_depth_choices()
        return entry

    def capture_time_depth(self):
        try:
            cfg=dict(method=self.w.td_method.currentText(),table_file=self.w.td_file.text().strip(),
                     coefficients=[float(v.strip()) for v in self.w.coefficients.text().replace('，',',').split(',') if v.strip()] if self.w.td_method.currentText()=='polynomial' else [],
                     time_unit=self.w.td_unit.currentText(),time_convention=self.w.td_convention.currentText(),depth_unit=self.w.td_depth_unit.currentText())
            return self.remember_time_depth(cfg)
        except (ValueError,OSError,KeyError):return None

    def apply_well_time_depth(self,name):
        well=next((w for w in self.w.library.wells if w['name']==name),None)
        if well is None:return
        self.capture_time_depth()
        entries=self.time_depth_relations
        labels=['不应用时深关系']+[entry['name'] for entry in entries]
        for i,entry in enumerate(entries,1):
            if labels.count(entry['name'])>1:labels[i]=entry['name']+' · '+entry['config'].get('table_file',entry['id'])
        index=next((i+1 for i,r in enumerate(entries) if r['id']==well.get('time_depth_id')),0)
        label,ok=QInputDialog.getItem(self.w,'应用时深关系 · '+name,'选择已加载的时深关系',labels,index,False)
        if not ok:return
        previous=well.get('time_depth_id');selected=labels.index(label)
        if selected:well['time_depth_id']=entries[selected-1]['id']
        else:well.pop('time_depth_id',None)
        try:self.persist_workspace()
        except OSError as exc:
            if previous:well['time_depth_id']=previous
            else:well.pop('time_depth_id',None)
            QMessageBox.warning(self.w,'关系未保存',str(exc));return
        self.signature=None;self.refresh_tree();self.w.status.setText(name+'：'+label)

    def open_saved_time_depth(self,ident):
        entry=next((r for r in self.time_depth_relations if r['id']==ident),None)
        if entry is None:return
        self.editing_time_depth_id=None
        cfg=entry['config'];w=self.w
        w.td_method.setCurrentText(cfg['method']);w.td_file.setText(cfg.get('table_file',''))
        if 'coefficients' in cfg:w.coefficients.setText(', '.join(map(str,cfg['coefficients'])))
        w.td_unit.setCurrentText(cfg['time_unit']);w.td_convention.setCurrentText(cfg['time_convention']);w.td_depth_unit.setCurrentText(cfg['depth_unit'])
        self.open_time_depth();self.editing_time_depth_id=ident

    def import_batch(self,panel,page):
        self.show_page(page);panel.choose_files();self.refresh_tree()

    def import_asset(self,kind):
        self.w.library.import_spatial(kind);self.refresh_tree()

    def build_menus(self):
        w=self.w;bar=w.menuBar()
        project=bar.addMenu('项目(&P)');data=bar.addMenu('数据(&D)')
        self.module_actions={}
        for spec in MODULES:
            if spec.key=='training':
                training=bar.addMenu(spec.title);self.module_actions[spec.key]=training.menuAction()
                from .algorithms.registry import ALGORITHM_SPECS
                self.training_actions={}
                for algorithm in ALGORITHM_SPECS.values():
                    self.training_actions[algorithm.name]=self.action(training,algorithm.title,lambda name=algorithm.name:self.open_training(name),guard=True)
            elif spec.key=='results':
                results=bar.addMenu(spec.title)
            else:
                self.module_actions[spec.key]=self.action(bar,spec.title,lambda page=spec.pages[0]:self.show_page(page))
        view=bar.addMenu('视图(&V)')
        self.action(project,'新建项目…',w.new_project,'Ctrl+N',guard=True)
        opened=self.action(project,'打开项目…',w.open_project,'Ctrl+O',QStyle.StandardPixmap.SP_DirOpenIcon,True)
        self.recent_menu=project.addMenu('最近打开的项目')
        self.refresh_recent_projects()
        saved=self.action(project,'保存项目设置',w.save_settings,'Ctrl+S',QStyle.StandardPixmap.SP_DialogSaveButton,True)
        self.action(project,'项目另存为…',w.save_project_as,'Ctrl+Shift+S',guard=True)
        outputs=self.action(project,'成果目录',w.open_outputs,icon=QStyle.StandardPixmap.SP_DirIcon)
        project.addSeparator();self.action(project,'退出',w.close,'Alt+F4')
        imports=data.addMenu('导入数据')
        self.action(imports,'新建井（仅需井名）…',self.create_new_well,guard=True)
        self.action(imports,'批量建井 / 导入井头信息（文件或粘贴）…',self.batch_import_well_headers,guard=True)
        imports.addSeparator()
        self.action(imports,'地震体 SEG-Y（显示 / 拉剖面）…',self.import_seismic,guard=True)
        self.action(imports,'井与测井曲线…',w.library.import_files,guard=True)
        self.action(imports,'地层分层 (Tops)…',self.import_well_formations,guard=True)
        self.action(imports,'实测压力点…',lambda:w.library.import_files(measured=True),guard=True)
        for title,kind in [('井口坐标…','coordinates'),('井轨迹…','trajectory'),('井震对比曲线…','curves')]:
            self.action(imports,title,lambda k=kind:self.import_asset(k),guard=True)
        imports.addSeparator()
        self.action(imports,'地震输入与单位…',lambda:self.show_page('well_curves','seismic'))
        data.addSeparator()
        self.action(data,'层位文件管理…',lambda:self.show_page('well_curves','horizons'))
        self.action(data,'检查井数据与地震对应关系',lambda:w.start_task('audit',[]),guard=True)
        self.action(results,'井曲线',lambda:self.show_page('well_curves'),'Ctrl+1')
        self.action(results,'成果图表',lambda:self.show_page('charts'),'Ctrl+5')
        self.action(results,'井震曲线对比…',self.open_well_seismic)
        self.action(results,'提取井旁地震道…',self.open_well_extraction)
        self.action(results,'提取平面属性…',self.open_plane_extraction)
        self.action(results,'地震切片',lambda:self.show_page('seismic_slices'),'Ctrl+6')
        self.action(results,'项目底图 Map',self.workspace.show_map,'Ctrl+M')
        windows=bar.addMenu('窗口(&W)')
        self.action(windows,'平铺绘图窗口',self.workspace.tile)
        self.action(windows,'层叠绘图窗口',self.workspace.area.cascadeSubWindows)
        windows.addSeparator()
        self.action(windows,'复制当前图件到剪贴板',self.copy_active_plot,'Ctrl+Shift+C')
        self.action(windows,'搜索项目对象',self.focus_tree_search,'Ctrl+F')
        help_menu=bar.addMenu('帮助(&H)')
        self.action(help_menu,'快速上手与快捷键一览…',self.open_help_dialog,'F1')
        self.action(help_menu,'检查 GitHub 新版本…',lambda:self.check_for_updates(manual=True))
        from .preferences import load_preferences
        self.auto_update_action=QAction('启动时自动检查更新',w)
        self.auto_update_action.setCheckable(True)
        self.auto_update_action.setChecked(bool(load_preferences().get('auto_check_updates',True)))
        self.auto_update_action.triggered.connect(self.toggle_auto_update_check)
        help_menu.addAction(self.auto_update_action)
        help_menu.addSeparator()
        self.action(help_menu,'导出诊断包（含错误日志）…',self.export_diagnostic_package)
        self.action(help_menu,'打开日志目录',self.open_logs_dir)
        self.action(help_menu,'打开用户数据与配置目录',self.open_user_data_dir)
        self.action(help_menu,'访问 GitHub 发布页',self.open_github_releases)
        view.addAction(self.project_dock.toggleViewAction());view.addAction(self.task_dock.toggleViewAction())
        self.parameter_action=QAction('显示参数面板',w);self.parameter_action.setCheckable(True);self.parameter_action.setChecked(True)
        self.parameter_action.triggered.connect(self.toggle_parameters);view.addAction(self.parameter_action)
        self.action(view,'恢复默认布局',self.reset_layout)
        toolbar=QToolBar('常用操作',w);toolbar.setObjectName('mainTools');toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18,18));toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon);w.addToolBar(toolbar)
        toolbar.addAction(opened);toolbar.addAction(saved);toolbar.addSeparator()
        import_button=QToolButton();import_button.setText('导入数据');import_button.setIcon(w.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        import_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon);import_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup);import_button.setMenu(imports)
        toolbar.addWidget(import_button);toolbar.addAction(outputs)
        toolbar.addSeparator();self.action(toolbar,'底图 Map',self.workspace.show_map)
        self.action(toolbar,'平铺窗口',self.workspace.tile)

    def open_training(self,name):
        self.w.algorithm.setCurrentIndex(self.w.algorithm.findData(name));self.show_page('training')

    def open_well_seismic(self,well=''):
        from .well_seismic_dialog import WellSeismicDialog
        dialog=WellSeismicDialog(self,well if isinstance(well,str) else '')
        try:dialog.exec()
        finally:
            dialog.cancel_work();dialog.viewer.stop();dialog.temporary.cleanup();dialog.deleteLater()

    def open_well_extraction(self,well=''):
        from .well_seismic_dialog import WellSeismicDialog
        dialog=WellSeismicDialog(self,well if isinstance(well,str) else '')
        dialog.set_extraction_mode()
        try:dialog.exec()
        finally:
            dialog.cancel_work();dialog.viewer.stop();dialog.temporary.cleanup();dialog.deleteLater()

    def open_plane_extraction(self,path=''):
        from .plane_attribute_dialog import PlaneAttributeDialog
        dialog=PlaneAttributeDialog(self,path if isinstance(path,str) else '')
        try:dialog.exec()
        finally:dialog.done(0);dialog.deleteLater()

    def register_planes(self,records):
        from copy import deepcopy
        old=deepcopy(self.plane_attributes);names={r['name'] for r in old}
        try:
            for record in records:
                path=self.w.project.resolve(record['path']);meta=json.loads((path/'plane.json').read_text(encoding='utf-8'))
                if meta.get('artifact')!='plane_attribute' or meta.get('status')!='completed':raise ValueError('平面成果尚未完成')
                if any(str(self.w.project.resolve(r['path'])).casefold()==str(path).casefold() for r in self.plane_attributes):continue
                record=dict(record,path=str(path));base=record['name'];number=1
                while record['name'] in names:number+=1;record['name']=base+f' ({number})'
                names.add(record['name']);self.plane_attributes.append(record)
            self.persist_workspace()
        except Exception:self.plane_attributes=old;raise
        self.signature=None;self.refresh_tree()

    def import_planes(self):
        folder=QFileDialog.getExistingDirectory(self.w,'选择平面成果目录或整批提取目录',str(self.w.project.path.parent))
        if not folder:return
        from .plane_attribute import load_preview
        from uuid import uuid4
        try:
            root=Path(folder);paths=[root] if (root/'plane.json').is_file() else sorted(root.glob('plane_*/plane.json'))
            paths=[path.parent if path.is_file() else path for path in paths]
            if not paths:raise ValueError('该目录不包含已提取的平面成果')
            records=[]
            for path in paths:
                meta,_=load_preview(path,1);records.append(dict(id=uuid4().hex,path=str(path),name=meta['name'],unit=meta['unit'],valid_points=meta['valid_points']))
            self.register_planes(records)
        except Exception as exc:QMessageBox.warning(self.w,'无法加载平面成果',str(exc))

    def show_plane(self,record,new_window=False):
        try:
            item=next((r for r in self.plane_attributes if r['id']==record['plane_attribute']),None)
            if item is None:raise ValueError('平面对象已移除')
            if new_window:self.workspace.new_plane_map(item)
            else:self.workspace.show_map();self.workspace.map.add_plane(item)
        except Exception as exc:QMessageBox.warning(self.w,'无法显示平面',str(exc))

    def rename_plane(self,record):
        item=next((r for r in self.plane_attributes if r['id']==record['plane_attribute']),None)
        if item is None:return
        name,ok=QInputDialog.getText(self.w,'重命名平面属性','名称',text=item['name']);name=name.strip()
        if not ok or not name or name==item['name']:return
        if any(r['name']==name for r in self.plane_attributes):QMessageBox.information(self.w,'名称重复','请使用不同名称。');return
        old=item['name'];item['name']=name
        try:self.persist_workspace()
        except Exception as exc:item['name']=old;QMessageBox.warning(self.w,'未保存',str(exc));return
        for panel in self.workspace.all_maps():
            for layer in panel.plane_layers:
                if layer['path']==item['path']:layer['name']=name
            panel.rebuild_plane_list();panel.draw_map(preserve=True)
        self.signature=None;self.refresh_tree()

    def plane_properties(self,record):
        from .plane_attribute import STATISTICS
        try:
            path=self.w.project.resolve(record['path']);meta=json.loads((path/'plane.json').read_text(encoding='utf-8'));parameters=meta['parameters']
            name=next((r['name'] for r in self.plane_attributes if r['id']==record['plane_attribute']),meta['name'])
            lines=[f'名称：{name}',f'源地震体：{meta["source"]["path"]}',f'源单位：{meta.get("source_unit",meta["source"].get("unit",""))}',f'成果单位：{meta["unit"]}',
                '提取类型：'+('固定时间' if parameters['mode']=='time' else '沿层位'),f'地震时间类型：{parameters["time_convention"]}',
                f'固定时间：{parameters.get("time_ms")} ms' if parameters['mode']=='time' else f'层位：{parameters["horizon_name"]}',
                f'时间偏移：{parameters["start_shift_ms"]} ms',f'窗口总宽：{parameters["window_ms"]} ms',
                '统计方式：'+STATISTICS.get(parameters['statistic'],'相邻有效样点线性取值'),f'至少有效比例：{parameters["min_valid_fraction"]:.0%}',
                f'线号范围：{parameters.get("line_range") or "全部实际道"}',f'实际道数：{meta["points"]:,}',f'有效取值数：{meta["valid_points"]:,}',f'数值范围：{meta["value_range"]}',f'成果目录：{path}']
            QMessageBox.information(self.w,'平面提取参数','\n'.join(lines))
        except Exception as exc:QMessageBox.warning(self.w,'无法读取平面参数',str(exc))

    def export_plane(self,record):
        item=next((r for r in self.plane_attributes if r['id']==record['plane_attribute']),None)
        if item is None:return
        target,_=QFileDialog.getSaveFileName(self.w,'导出完整平面数据',item['name']+'.csv','CSV (*.csv)')
        if not target:return
        if Path(target).suffix.lower()!='.csv':target+='.csv'
        from .plane_attribute_dialog import PlaneAttributeDialog
        dialog=PlaneAttributeDialog(self);dialog.export_existing(self.w.project.resolve(item['path']),target)
        try:dialog.exec()
        finally:dialog.stop();dialog.deleteLater()

    def remember_section(self,ident,record,metadata):
        from copy import deepcopy
        if not record:return
        entry=dict(id=ident,source=metadata['source'],name=record['label'],parameters=deepcopy(record))
        previous=next((r for r in self.section_views if r['id']==ident),None)
        if previous==entry:return
        if previous:self.section_views.remove(previous)
        self.section_views.append(entry);self.signature=None
        if hasattr(self,'view_save_timer'):self.view_save_timer.start()

    def save_view_state(self):
        try:self.persist_workspace()
        except Exception as exc:self.w.status.setText('视图设置未保存：'+str(exc))

    def open_section_view(self,record):
        from copy import deepcopy
        item=next((r for r in self.section_views if r['id']==record['section_view']),None)
        if item is None:return
        if not any(r['path']==item['source'] for r in self.map_sources()):
            QMessageBox.information(self.w,'源数据未加载','请先将该视图的源地震体重新导入项目。');return
        panel=self.workspace.map
        from .volume_reader import stamp
        path=self.w.project.resolve(item['source']);actual=path/'pressure.sgy' if path.is_dir() else path
        fresh=panel.metadata and panel.metadata.get('path')==item['source'] and panel.metadata.get('stamp')==stamp(actual)
        if fresh and item['id'] in self.workspace.sections and panel.paths.get(item['id'])==item['parameters']:
            sub=self.workspace.sections[item['id']];sub.show();self.workspace.area.setActiveSubWindow(sub);self.workspace.tile();return
        self.open_map_source(item['source']);panel.pending_saved_section=deepcopy(item)
        if not fresh and panel.metadata and panel.metadata.get('path')==item['source']:panel.reload();return
        if panel.metadata and panel.metadata.get('path')==item['source']:panel.restore_saved_section()

    def page_changed(self,index):
        if index in self.parameter_pages:
            self.parameters.setCurrentIndex(self.parameter_pages[index])
            self.parameter_dock.setWindowTitle('地震切片参数' if index==6 else '成果图表参数')
            self._switching=True;self.parameter_dock.setVisible(self.parameter_user_visible);self._switching=False
        else:
            self._switching=True;self.parameter_dock.hide();self._switching=False

    def parameter_visibility(self,visible):
        if not getattr(self,'_switching',False) and self.w.pages.currentIndex() in self.parameter_pages:
            self.parameter_user_visible=visible;self.parameter_action.setChecked(visible)

    def toggle_parameters(self,visible):
        self.parameter_user_visible=visible;self.page_changed(self.w.pages.currentIndex())

    def reveal_parameters(self):
        if self.w.pages.currentIndex() not in self.parameter_pages:self.show_page('seismic_slices')
        self.parameter_user_visible=True;self.parameter_action.setChecked(True);self.page_changed(self.w.pages.currentIndex())

    def well_matching_settings(self):
        dialog=QDialog(self.w);dialog.setWindowTitle('井震空间匹配设置');layout=QVBoxLayout(dialog)
        form=QFormLayout();distance=self.w.catalog.distance;vertical=self.w.catalog.vertical
        form.addRow('井到地震道最大距离',distance);form.addRow(vertical);layout.addLayout(form)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(dialog.accept);layout.addWidget(buttons)
        # Restore ownership after closing; these are the original project controls.
        dialog.exec();distance.setParent(self.w.catalog);vertical.setParent(self.w.catalog);distance.hide();vertical.hide()

    def reset_layout(self):
        w=self.w
        for dock,area in [(self.project_dock,Qt.DockWidgetArea.LeftDockWidgetArea),(self.parameter_dock,Qt.DockWidgetArea.RightDockWidgetArea),(self.task_dock,Qt.DockWidgetArea.BottomDockWidgetArea)]:
            w.addDockWidget(area,dock)
        self.project_dock.show();self.task_dock.show();self.parameter_user_visible=True
        if hasattr(self,'parameter_action'):self.parameter_action.setChecked(True)
        w.resizeDocks([self.project_dock,self.parameter_dock],[220,320],Qt.Orientation.Horizontal)
        w.resizeDocks([self.task_dock],[140],Qt.Orientation.Vertical)
        self.page_changed(w.pages.currentIndex())

    def project_changed(self):
        if hasattr(self,'view_save_timer'):self.view_save_timer.stop()
        self.editing_time_depth_id=None
        self.w.project_label.setToolTip(str(self.w.project.path))
        self.w.setWindowTitle(f'{self.w.settings.get("name",self.w.project.path.stem)} · 超压预测工作站')
        key=str(self.w.project.path.resolve())
        if key!=self.project_key:
            self.results=[];self.project_key=key
            self.curve_viewer.reset()
            self.workspace.reset_project()
        state=self.w.settings.get('workspace',{})
        self.results=list(state.get('results',[]))
        self.model_aliases=dict(state.get('model_aliases',{}))
        self.time_depth_relations=list(state.get('time_depth_relations',[]))
        self.well_seismic_state=dict(state.get('well_seismic',{}))
        self.plane_attributes=list(state.get('plane_attributes',[]));self.section_views=list(state.get('section_views',[]))
        self.w.refresh_seismic_time_depth_choices(state.get('seismic_time_depth_id') or '')
        self.extra_volumes=list(state.get('seismic_volumes',[]))
        self.saved_map_state=dict(state.get('map',{}))
        self.workspace.map.restore_plane_layers(self.saved_map_state.get('plane_layers',[]))
        self.workspace.restore_plane_maps(state.get('plane_map_views',[]))
        for attr,key in [('bundle_path','well_model'),('seismic_bundle','seismic_model'),('refit_cv','refit_cv')]:
            getattr(self.w,attr).setText(state.get(key,''))
        self.map_signature=None
        self.signature=None;self.refresh_tree()

    def register_result(self,event):
        if self.w.task_command=='cross-validate' and event.get('artifact') is None:return
        artifact=event.get('artifact') or ('final_model' if self.w.task_command in ('train','refit',None) else self.w.task_command)
        if artifact in ('audit','seismic_index','seismic_view'):return
        record={'path':event['path'],'artifact':artifact,'smoke':event.get('smoke',False)}
        if record not in self.results:self.results.append(record)
        self.signature=None;self.refresh_tree()

    def workspace_settings(self):
        panel=self.workspace.map
        map_state=dict(source=(panel.dataset.currentData() or {}).get('path',''),coordinates=panel.coordinates.currentData(),
                       time_ms=panel.time.value(),time_slice=panel.attribute.isChecked(),equal_scale=panel.equal_scale.isChecked(),
                       sections=[dict(record,view_id=key) for key,record in list(panel.paths.items())[:64]])
        map_state['plane_layers']=panel.plane_layers
        return dict(results=self.results,seismic_volumes=self.extra_volumes,model_aliases=self.model_aliases,time_depth_relations=self.time_depth_relations,well_seismic=self.well_seismic_state,
                    seismic_time_depth_id=self.w.seismic_time_depth_choice.currentData() or '',
                    well_model=self.w.bundle_path.text().strip(),seismic_model=self.w.seismic_bundle.text().strip(),
                    refit_cv=self.w.refit_cv.text().strip(),map=map_state,plane_attributes=self.plane_attributes,section_views=self.section_views,plane_map_views=self.workspace.plane_map_states())

    def persist_workspace(self):
        """Persist completed artifacts without collecting partially edited parameters."""
        from copy import deepcopy
        import yaml
        from .config import Project
        cfg=deepcopy(self.w.settings);cfg['workspace']=deepcopy(self.workspace_settings())
        cfg.setdefault('project_data',{})['pressure_result']=self.w.pressure_result.text().strip()
        cfg['project_data']['wells']=deepcopy(self.w.library.wells)
        cfg['project_data']['well_assets']=deepcopy(self.w.catalog.assets)
        cfg['project_data']['horizons']=deepcopy(self.w.catalog.horizons)
        cfg['rock_physics']=self.w.rock_physics.collect_state()
        cfg['basin_modeling']=self.w.basin_modeling.collect_state()
        cfg['traditional_prediction']=self.w.traditional.collect()
        temp=self.w.project.path.with_suffix('.yaml.tmp')
        temp.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
        temp.replace(self.w.project.path)
        self.w.settings=cfg;self.w.project=Project(self.w.project.path,cfg)

    def map_sources(self):
        w=self.w;headers={key:edit.value() for key,edit in w.header_edits.items()}
        sources=[]
        confirmed=w.geometry_confirmed_signature is not None and w.geometry_confirmed_signature==w.geometry_config()[1]
        for name,edit,unit in [('密度',w.den_path,w.den_unit.currentText()),('波阻抗',w.ip_path,w.ip_unit.currentText())]:
            if confirmed and edit.text().strip():sources.append(dict(label=name+' · '+Path(edit.text().strip()).name,path=str(w.project.resolve(edit.text().strip())),unit=unit,positive_only=True))
        sources.extend(dict(item,path=str(w.project.resolve(item['path']))) for item in self.extra_volumes)
        def _seismic_result_label_unit(res_path):
            t_label, t_unit = '预测压力', 'MPa'
            try:
                meta_file = w.project.resolve(res_path) / 'result.json'
                if meta_file.is_file():
                    rmeta = json.loads(meta_file.read_text(encoding='utf-8'))
                    tc = str(rmeta.get('target_curve') or 'Pp')
                    tu = str(rmeta.get('target_unit') if rmeta.get('target_unit') is not None else rmeta.get('pressure_unit', 'MPa'))
                    if rmeta.get('target_is_pressure') is False or (tc != 'Pp' and tu not in ('MPa', 'kPa', 'psi')):
                        t_label, t_unit = f'预测{tc}', (tu or '无量纲')
            except Exception:
                pass
            return t_label, t_unit
        for result in self.results:
            if result['artifact'] in ('seismic_volume','seismic_trial'):
                t_lbl, t_u = _seismic_result_label_unit(result['path'])
                sources.append(dict(path=result['path'],label=f'{t_lbl} · '+Path(result['path']).name,unit=t_u))
        if w.pressure_result.text().strip():
            path=str(w.project.resolve(w.pressure_result.text().strip()))
            t_lbl, t_u = _seismic_result_label_unit(path)
            sources.append(dict(path=path,label=f'{t_lbl} · '+Path(path).name,unit=t_u))
        unique={}
        assets=[]
        for asset in w.catalog.assets:
            if asset.get('kind') in ('coordinates','trajectory'):assets.append(dict(asset,path=str(w.project.resolve(asset['path']))))
        from copy import deepcopy
        library=deepcopy(w.library.wells)
        for well in library:
            for ref in well.get('curves',[]):ref['path']=str(w.project.resolve(ref['path']))
        for item in sources:
            item=dict(item);item.setdefault('headers',headers);item.setdefault('time_convention',w.seismic_convention.currentText())
            item['well_assets']=assets;item['well_max_distance']=w.catalog.distance.value()
            item['well_library']=library;item['time_depth_relations']=deepcopy(self.time_depth_relations);item['project_path']=str(w.project.path)
            unique.setdefault(item['path'],item)
        # A per-file import mapping must win over a prediction-input reference
        # to the same file; otherwise the user's header edits are silently lost.
        for entry in self.extra_volumes:
            path=str(w.project.resolve(entry['path']))
            if path in unique:
                unique[path].update({key:entry[key] for key in ('headers','time_convention','label','unit') if key in entry})
        return list(unique.values())

    def refresh_map_sources(self):
        sources=self.map_sources();signature=json.dumps(sources,sort_keys=True,ensure_ascii=False)
        if signature!=self.map_signature:
            self.map_signature=signature
            selected={'path':self.saved_map_state.get('source','')} if self.workspace.map.desired_config is None and self.saved_map_state else None
            self.workspace.map.set_datasets(sources,selected)

    def restore_map_state(self,metadata):
        state=self.saved_map_state
        if not state or str(self.w.project.resolve(state.get('source','')))!=metadata['path']:return
        self.saved_map_state={};panel=self.workspace.map
        if state.get('coordinates')=='lines':panel.coordinates.setCurrentIndex(0)
        panel.equal_scale.setChecked(state.get('equal_scale',False))
        panel.time.setValue(state.get('time_ms',panel.time.value()))
        panel.attribute.setChecked(state.get('time_slice',False))
        from copy import deepcopy
        for record in deepcopy(state.get('sections',[])[:64]):
            if record.get('mode') not in ('inline','crossline','arbitrary','polyline'):continue
            ident=record.pop('view_id',None)
            if ident:
                panel.paths[ident]=record;panel.active_line=ident;panel.request_active_section()

    def edit_seismic_source(self,record):
        if not record.get('extra_volume'):
            self.show_page('well_curves','seismic');return
        entry=next((item for item in self.extra_volumes if item['path']==record['path']),None)
        if entry is None:return
        from .seismic_import import SeismicImportDialog
        from .ui_style import cleanup_dialog
        initial=dict(headers={key:edit.value() for key,edit in self.w.header_edits.items()},time_convention=self.w.seismic_convention.currentText())
        initial.update(entry)
        dialog=SeismicImportDialog(self.w,self.w.project.resolve(entry['path']),initial)
        try:
            if dialog.exec()==QDialog.DialogCode.Accepted:
                entry.update(dialog.values())
                self.w.invalidate_seismic_geometry()
                self.refresh_tree()
                for kind,edit in (('density',self.w.den_path),('impedance',self.w.ip_path)):
                    if edit.text().strip() and self.w.project.resolve(edit.text())==self.w.project.resolve(entry['path']):self.w.use_project_seismic_input(kind)
                self.persist_workspace()
        finally:
            cleanup_dialog(dialog)

    def assign_prediction_source(self,kind,path):
        self.w.refresh_project_seismic_inputs();choice=self.w.project_seismic_choices[kind]
        index=choice.findData(str(self.w.project.resolve(path)))
        if index>=0:choice.setCurrentIndex(index);self.w.use_project_seismic_input(kind);self.show_page('seismic_prediction')

    def import_seismic(self):
        from .seismic_import import SeismicImportDialog
        from .ui_style import cleanup_dialog
        initial=dict(headers={key:edit.value() for key,edit in self.w.header_edits.items()},time_convention=self.w.seismic_convention.currentText())
        resolved_existing=[dict(item,path=str(self.w.project.resolve(item['path']))) for item in self.extra_volumes]
        dialog=SeismicImportDialog(
            self.w,
            None,
            initial,
            start_dir=str(self.w.project.path.parent),
            existing_volumes=resolved_existing,
        )
        try:
            if dialog.exec()!=QDialog.DialogCode.Accepted:return
            vals=dialog.values()
        finally:
            cleanup_dialog(dialog)
        target=str(Path(vals['path']).resolve())
        existing=next((item for item in self.extra_volumes if str(self.w.project.resolve(item['path']))==target),None)
        if existing is not None:existing.update(vals)
        else:self.extra_volumes.append(vals)
        self.signature=None;self.refresh_tree();self.workspace.show_map()
        self.open_map_source(target)
        self.persist_workspace()

    def open_map_source(self,path):
        self.refresh_map_sources();panel=self.workspace.map;target=str(self.w.project.resolve(path))
        for i in range(panel.dataset.count()):
            if panel.dataset.itemData(i)['path']==target:
                panel.dataset.setCurrentIndex(i);break
        self.workspace.show_map()

    def entries(self):
        w=self.w
        groups={key:[] for key in ('井','1D盆地模拟','地震输入','时深关系','层位','平面属性','绘图视图','模型','预测与验证成果')}
        def basin_children(well_name,bcfg):
            ev_count=len(bcfg.get('events',[]))
            hf_count=len(bcfg.get('heat_flow_history',[]))
            ro_count=len(bcfg.get('observed_ro',[]))
            bht_count=len(bcfg.get('observed_bht',[]))
            return [
                (f'地层表 (Strat) ({ev_count} 行)',dict(page=9,basin_well=well_name,basin_section='stratigraphy')),
                ('岩性配比 (Lith Mix)',dict(page=9,basin_well=well_name,basin_section='lith_mix')),
                (f'热流史与 SWIT ({hf_count} 点)',dict(page=9,basin_well=well_name,basin_section='thermal')),
                (f'实测 Ro ({ro_count} 点)',dict(page=9,basin_well=well_name,basin_section='ro')),
                (f'实测地温 BHT ({bht_count} 点)',dict(page=9,basin_well=well_name,basin_section='bht')),
            ]
        basin_wells=getattr(w.basin_modeling,'wells',{})
        table=w.td_method.currentText()=='table';unit=w.td_unit.currentText();depth=w.td_depth_unit.currentText();convention='双程' if w.td_convention.currentText()=='twt' else '单程'
        path=w.td_file.text().strip() if table else ''
        label=('表：'+(Path(path).name if path else '未选择文件')) if table else f'公式（{unit} → {depth}）'
        details=(str(w.project.resolve(path)) if path else '未选择时深表') if table else '公式系数（常数、一次、二次、三次）：'+w.coefficients.text()
        details+=f'\n时间：{unit}，{convention}；输出深度：{depth}'
        from .project_removal import same_relation
        try:
            current=dict(method=w.td_method.currentText(),coefficients=[float(v.strip()) for v in w.coefficients.text().replace('，',',').split(',') if v.strip()],table_file=path,time_unit=unit,depth_unit=depth,time_convention=w.td_convention.currentText())
            saved=any(same_relation(current,e['config'],lambda p:str(w.project.resolve(p))) for e in self.time_depth_relations)
        except ValueError:saved=False
        if (path if table else w.coefficients.text().strip()) and not saved:
            groups['时深关系'].append(('当前编辑 · '+label,dict(page=2,time_depth=True,path=path,details=details)))
        for entry in self.time_depth_relations:
            cfg=entry['config'];details=cfg.get('table_file','公式系数：'+str(cfg.get('coefficients',[])))
            selected=w.seismic_time_depth_choice.currentData()==entry['id']
            groups['时深关系'].append((('地震预测已选 · ' if selected else '已加载 · ')+entry['name'],dict(page=2,time_depth=True,relation_id=entry['id'],path=cfg.get('table_file',''),details=details)))
        library_well_names=set()
        for well in w.library.wells:
            library_well_names.add(well['name'])
            children=[]
            entry=next((r for r in self.time_depth_relations if r['id']==well.get('time_depth_id')),None)
            if entry:children.append(('时深关系 · '+entry['name'],dict(well=well['name'],well_time_depth=True,page=0)))
            formations=well.get('formations') or []
            if formations:
                children.append((f'地层分层 ({len(formations)} 层)',dict(page=0,well=well['name'],well_formations=True)))
            if well['name'] in basin_wells:
                children.append(('1D盆地模拟',dict(page=9,basin_well=well['name'],basin_root=True,basin_section='',children=basin_children(well['name'],basin_wells[well['name']]))))
            for curve in well['curves']:
                label=curve['name']+(' · 实测点' if curve.get('role')=='measurement' else ' · 时间域' if curve.get('axis_domain')=='time' else '')
                rec=dict(page=0,well=well['name'],curve=curve['name'],path=curve['path'])
                if curve.get('role')=='prediction':
                    is_pc=curve.get('column')=='pressure_coefficient'
                    info_lines=[f"类型：机器学习预测{'压力系数' if is_pc else '压力'}（仅用于对比，不参与模型训练）"]
                    if curve.get('model_name'):
                        info_lines.append(f"来源模型：{curve['model_name']}")
                    if is_pc and curve.get('fluid_density') is not None:
                        info_lines.append(f"换算水密度：{curve['fluid_density']:g} g/cm³（g=9.8 m/s²）")
                    if curve.get('evaluation_role_label'):
                        info_lines.append(f"井角色：{curve['evaluation_role_label']}")
                    if curve.get('result'):
                        info_lines.append(f"成果目录：{curve['result']}")
                    rec['details']='\n'.join(info_lines)
                children.append((label,rec))
            for index,asset in enumerate(w.catalog.assets):
                if well['name'] not in asset.get('wells',[asset.get('well_name','')]):continue
                label={'curves':'剖面对比曲线','coordinates':'井口坐标','trajectory':'井轨迹'}[asset['kind']]
                children.append((label+' · '+Path(asset['path']).name,dict(page=0,well=well['name'],path=asset['path'],asset=index)))
            wh=well.get('wellhead') or {}
            details_parts=[]
            if wh.get('x') is not None and wh.get('y') is not None:
                details_parts.append(f"井口坐标：X={wh['x']:g} m, Y={wh['y']:g} m")
            if wh.get('kb_m') is not None:
                details_parts.append(f"补心海拔 KB={wh['kb_m']:g} m")
            if formations:
                details_parts.append(f"地层分层：{len(formations)} 层")
            if well.get('notes'):
                details_parts.append(f"备注：{well['notes']}")
            well_rec=dict(page=0,well=well['name'],children=children)
            if details_parts:
                well_rec['details']='\n'.join(details_parts)
            groups['井'].append((well['name'],well_rec))
        for bname,bcfg in basin_wells.items():
            if bname in library_well_names:
                continue
            groups['1D盆地模拟'].append((bname,dict(page=9,basin_well=bname,basin_root=True,basin_standalone=True,basin_section='',children=basin_children(bname,bcfg))))
        for name,edit in [('密度',w.den_path),('波阻抗',w.ip_path)]:
            if edit.text().strip():groups['地震输入'].append((name+' · '+Path(edit.text()).name,dict(path=edit.text().strip(),seismic_source=True)))
        for item in self.extra_volumes:
            groups['地震输入'].append((item['label'],dict(path=item['path'],seismic_source=True,extra_volume=True)))
        for plane in self.plane_attributes:groups['平面属性'].append((plane['name']+' ['+plane.get('unit','')+']',dict(plane_attribute=plane['id'],path=plane['path'])))
        for section in self.section_views:groups['绘图视图'].append(('剖面 · '+section['name']+' · '+Path(section['source']).name,dict(section_view=section['id'],path=section['source'])))
        for ident,(sub,_) in self.workspace.plane_maps.items():groups['绘图视图'].append((sub.windowTitle(),dict(plane_map_view=ident)))
        loaded_sources={str(Path(entry['source']).resolve()) for entry in w.slices.horizon_entries.values()}
        for i,cfg in enumerate(w.catalog.horizons):
            if str(w.project.resolve(cfg['path'])) not in loaded_sources:groups['层位'].append((cfg.get('display_name',Path(cfg['path']).name),dict(page=0,tab=2,path=cfg['path'],horizon=i)))
        for key,cfg in w.slices.horizon_entries.items():groups['层位'].append((cfg['label'],dict(page=6,path=cfg['source'],layer=key)))
        for path in self.model_paths():
            groups['模型'].append((self.model_label(path),dict(page=3,path=path,model=True)))
        paths={}
        if w.pressure_result.text().strip():paths[w.pressure_result.text().strip()]='seismic_volume'
        for result in self.results:
            if result['artifact']=='final_model':
                continue
            if result['artifact'] not in ('seismic_index','seismic_view'):paths[result['path']]=result['artifact']
        for path,kind in paths.items():
            if kind=='final_model':continue
            prefix={'traditional_trend':'正常压实趋势 · ','traditional_prediction':'Eaton 预测 · ','rock_physics':'岩石物理 · ','basin_modeling':'1D盆地模拟 · '}.get(kind,'')
            groups['预测与验证成果'].append((prefix+Path(path).name,dict(page=6 if kind in ('seismic_volume','seismic_trial') else 4,path=path,result=kind)))
        return groups

    def refresh_tree(self):
        self.refresh_model_choices()
        self.w.refresh_project_seismic_inputs()
        self.w.update_project_seismic_summary()
        self.w.refresh_seismic_time_depth_choices()
        self.refresh_map_sources()
        groups=self.entries();signature=json.dumps(groups,ensure_ascii=False,sort_keys=True)
        if signature==self.signature:return
        self.signature=signature
        expanded={self.tree.topLevelItem(i).text(0).split('  (')[0]:self.tree.topLevelItem(i).isExpanded() for i in range(self.tree.topLevelItemCount())}
        selected=self.tree.currentItem();selected_data=selected.data(0,Qt.ItemDataRole.UserRole) if selected else None
        selection=[item.data(0,Qt.ItemDataRole.UserRole) for item in self.tree.selectedItems()]
        expanded_nodes={}
        def remember(node):
            key=json.dumps(node.data(0,Qt.ItemDataRole.UserRole) or {},sort_keys=True,ensure_ascii=False)
            expanded_nodes[key]=node.isExpanded()
            for i in range(node.childCount()):remember(node.child(i))
        for i in range(self.tree.topLevelItemCount()):remember(self.tree.topLevelItem(i))
        self.tree.clear()
        routes={'井':(0,None),'1D盆地模拟':(9,None),'地震输入':(0,1),'时深关系':(2,None),'层位':(0,2),'平面属性':(0,None),'绘图视图':(0,None),'模型':(1,None),'预测与验证成果':(4,None)}
        def append(parent,label,record):
            children=record.get('children',[]);data={key:value for key,value in record.items() if key!='children'}
            child=QTreeWidgetItem([label]);child.setData(0,Qt.ItemDataRole.UserRole,data);child.setToolTip(0,record.get('details',record.get('path','')));parent.addChild(child)
            child.setIcon(0,self.w.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon if children else QStyle.StandardPixmap.SP_FileIcon))
            if data==selected_data:self.tree.setCurrentItem(child,0,QItemSelectionModel.SelectionFlag.NoUpdate)
            if data in selection:child.setSelected(True)
            for name,item in children:append(child,name,item)
            child.setExpanded(expanded_nodes.get(json.dumps(data,sort_keys=True,ensure_ascii=False),False))
        for title,items in groups.items():
            parent=QTreeWidgetItem([f'{title}  ({len(items)})']);page,tab=routes[title]
            parent.setData(0,Qt.ItemDataRole.UserRole,dict(page=page,tab=tab,group=title));parent.setIcon(0,self.w.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon));self.tree.addTopLevelItem(parent)
            parent.setExpanded(expanded.get(title,True))
            for label,record in items:
                append(parent,label,record)
        if hasattr(self,'tree_search') and self.tree_search.text().strip():
            self.filter_tree(self.tree_search.text())

    def focus_tree_search(self):
        self.project_dock.show();self.project_dock.raise_()
        self.tree_search.setFocus();self.tree_search.selectAll()

    def filter_tree(self, query: str):
        needle = (query or '').strip().lower()
        def apply_node(item) -> bool:
            text_match = (not needle) or (needle in item.text(0).lower())
            child_match = False
            for i in range(item.childCount()):
                if apply_node(item.child(i)):
                    child_match = True
            visible = text_match or child_match
            item.setHidden(not visible)
            if needle and child_match:
                item.setExpanded(True)
            return visible
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if not needle:
                top.setHidden(False)
                for j in range(top.childCount()):
                    apply_node(top.child(j))
            else:
                has_match = False
                for j in range(top.childCount()):
                    if apply_node(top.child(j)):
                        has_match = True
                top.setHidden(not has_match)
                if has_match:
                    top.setExpanded(True)

    def refresh_recent_projects(self, prefs_path=None):
        if not hasattr(self, 'recent_menu'):
            return
        from .preferences import load_preferences, clear_recent_projects
        self.recent_menu.clear()
        items = load_preferences(prefs_path).get('recent_projects', [])
        valid = [p for p in items if Path(p).is_file()]
        if not valid:
            empty = self.recent_menu.addAction('（暂无最近项目）')
            empty.setEnabled(False)
            return
        for idx, raw_path in enumerate(valid, 1):
            p = Path(raw_path)
            label = f'{idx}. {p.stem}  ({p.parent})'
            self.action(self.recent_menu, label, lambda target=str(p): self.w.open_project_path(target), guard=True)
        self.recent_menu.addSeparator()
        self.action(self.recent_menu, '清空最近列表', lambda: (clear_recent_projects(prefs_path), self.refresh_recent_projects(prefs_path)))

    def copy_active_plot(self):
        sub = self.workspace.area.activeSubWindow() if hasattr(self, 'workspace') else None
        candidates = []
        if sub is not None and sub.widget() is not None:
            candidates.append(sub.widget())
        current_page = self.w.pages.currentWidget() if hasattr(self.w, 'pages') else None
        if current_page is not None:
            candidates.append(current_page)
        for widget in candidates:
            fn = getattr(widget, 'copy_to_clipboard', None)
            if callable(fn):
                fn()
                return
        self.w.status.setText('当前活动窗口不支持复制图件，请先点击一个绘图窗口。')

    def on_tree_item_clicked(self,item,column=0):
        # Single plain left-click on a well curve plots it immediately; Ctrl/Shift multi-select is preserved.
        if QApplication.keyboardModifiers()!=Qt.KeyboardModifier.NoModifier:return
        if len(self.tree.selectedItems())>1:return
        record=dict(item.data(0,Qt.ItemDataRole.UserRole) or {})
        if 'curve' in record:
            self.open_record(record)

    def open_item(self,item,*_):
        record=dict(item.data(0,Qt.ItemDataRole.UserRole) or {})
        self.open_record(record)

    def open_record(self,record):
        if record.get('plane_attribute'):self.show_plane(record);return
        if record.get('section_view'):self.open_section_view(record);return
        if record.get('plane_map_view'):
            entry=self.workspace.plane_maps.get(record['plane_map_view'])
            if entry:entry[0].show();self.workspace.area.setActiveSubWindow(entry[0])
            return
        if record.get('relation_id'):self.open_saved_time_depth(record['relation_id']);return
        if record.get('well_time_depth'):self.apply_well_time_depth(record['well']);return
        if record.get('well_formations'):self.edit_well_info(record['well'],initial_tab=2);return
        if record.get('basin_well'):
            self.open_basin_for_well(record['basin_well'],record.get('basin_section',''));return
        if record.get('result')=='rock_physics':
            try:self.workspace.open_rock_physics(self.w.project.resolve(record['path']))
            except Exception as exc:QMessageBox.warning(self.w,'无法查看岩石物理成果',str(exc))
            return
        if record.get('result')=='basin_modeling':
            try:self.workspace.open_basin_modeling(self.w.project.resolve(record['path']))
            except Exception as exc:QMessageBox.warning(self.w,'无法查看 1D 盆地模拟成果',str(exc))
            return
        if record.get('seismic_source'):
            self.open_map_source(record['path']);return
        if record.get('result') in ('seismic_volume','seismic_trial'):
            self.open_map_source(record['path']);return
        if record.get('result') in ('traditional_trend','traditional_prediction'):
            try:self.workspace.open_traditional(self.w.project.resolve(record['path']))
            except Exception as exc:QMessageBox.warning(self.w,'无法查看传统方法成果',str(exc))
            return
        self.show_page(record.get('page',0),record.get('tab'))
        if 'curve' in record:
            well=next((well for well in self.w.library.wells if well['name']==record['well']),None)
            if well is not None:
                curve=next((curve for curve in well['curves'] if curve['name']==record['curve']),None)
                if curve:self.curve_viewer.show_curve(well['name'],curve)
        if 'asset' in record:
            index=record['asset']
            if index<len(self.w.catalog.assets):
                self.w.catalog.list.setCurrentRow(index);self.w.catalog.edit_asset()
        if record.get('model'):
            path=str(self.w.project.resolve(record['path']));self.w.bundle_path.setText(path);self.w.seismic_bundle.setText(path)
            self.w.status.setText('已选择预测模型：'+self.model_label(path))
        if 'horizon' in record:self.w.catalog.hlist.setCurrentRow(record['horizon'])
        if 'layer' in record:
            self.w.slices.control_tabs.setCurrentIndex(1)
            for i in range(self.w.slices.horizon_list.count()):
                candidate=self.w.slices.horizon_list.item(i)
                if candidate.data(Qt.ItemDataRole.UserRole)==record['layer']:self.w.slices.horizon_list.setCurrentRow(i)
        if 'result' in record:
            path=str(self.w.project.resolve(record['path']))
            if record['page']==6:
                self.w.slices.result_dir.setText(path);self.w.slices.load_result()
            else:
                try:self.w.charts.load_directory(path)
                except Exception as exc:QMessageBox.warning(self.w,'无法查看成果',str(exc))

    def context_menu(self,pos):
        item=self.tree.itemAt(pos)
        if item is None:return
        record=dict(item.data(0,Qt.ItemDataRole.UserRole) or {})
        menu=QMenu(self.tree)
        self.build_context_menu(menu,record,item)
        # Pause background tree refresh while the context menu is open so
        # QTreeWidgetItems cannot be destroyed underneath an open menu action.
        was_active=self.timer.isActive()
        if was_active:self.timer.stop()
        try:
            menu.exec(self.tree.viewport().mapToGlobal(pos))
        finally:
            menu.deleteLater()
            if was_active and not self.w.isHidden():
                self.timer.start()

    def build_context_menu(self,menu,record,item=None):
        if record.get('group')=='平面属性':
            menu.addAction('提取平面属性…',self.open_plane_extraction);menu.addAction('加载已有平面成果…',self.import_planes)
        if record.get('plane_attribute'):
            menu.addAction('显示到底图',lambda:self.show_plane(record));menu.addAction('重命名…',lambda:self.rename_plane(record))
            menu.addAction('在新底图窗口显示',lambda:self.show_plane(record,new_window=True))
            menu.addAction('查看提取参数',lambda:self.plane_properties(record))
            menu.addAction('导出平面数据 CSV…',lambda:self.export_plane(record))
        if record.get('section_view'):menu.addAction('打开剖面视图',lambda:self.open_section_view(record))
        well=record.get('well','')
        time_depth=record.get('group')=='时深关系' or record.get('time_depth')
        if time_depth:
            action=menu.addAction('加载时深关系…',self.load_time_depth);action.setEnabled(self.w.process is None)
            menu.addAction('设置转换公式…',lambda:self.open_time_depth('polynomial'))
            menu.addAction('查看 / 修改参数…',lambda:self.open_saved_time_depth(record['relation_id']) if record.get('relation_id') else self.open_time_depth())
            if record.get('relation_id'):
                menu.addAction('用于地震预测',lambda:(self.w.seismic_time_depth_choice.setCurrentIndex(self.w.seismic_time_depth_choice.findData(record['relation_id'])),self.show_page('seismic_prediction')))
        if 'curve' in record:
            curves=[dict(selected.data(0,Qt.ItemDataRole.UserRole)) for selected in self.tree.selectedItems() if 'curve' in (selected.data(0,Qt.ItemDataRole.UserRole) or {})]
            if len(curves)>1:
                action=menu.addAction(f'绘制所选曲线（{len(curves)} 条）',lambda records=curves:self.plot_curve_objects(records))
                action.setEnabled(len({entry['well'] for entry in curves})==1)
                action.setToolTip('第一版支持同一口井的多条曲线，共用深度轴。')
                overlay=menu.addAction(f'叠加所选曲线（{len(curves)} 条）',lambda records=curves:self.plot_curve_objects(records,overlay=True))
                overlay.setEnabled(len({entry['well'] for entry in curves})==1)
                overlay.setToolTip('同井曲线叠加在一个图框；相同单位共用横轴，不同单位使用独立横轴。')
                sel_wells_c=list(dict.fromkeys(entry['well'] for entry in curves))
                sel_names_c=list(dict.fromkeys(entry['curve'] for entry in curves if entry.get('curve')!='Depth'))
                if sel_names_c:
                    menu.addAction(f'导出所选曲线（{len(sel_names_c)} 条）…',lambda ws=sel_wells_c,cs=sel_names_c:self.export_well_curves(preselect_wells=ws,preselect_curves=cs))
                menu.addSeparator()
            else:
                menu.addAction('绘制该曲线',lambda rec=dict(record):self.open_record(rec))
                if record.get('curve')!='Depth':
                    menu.addAction('导出该曲线…',lambda wname=well,cname=record['curve']:self.export_well_curves(preselect_wells=[wname],preselect_curves=[cname]))
                menu.addSeparator()
        if record.get('group')=='井' or well:
            if record.get('group')=='井':
                menu.addAction('新建井（仅需井名）…',self.create_new_well)
                menu.addAction('批量建井 / 导入井头信息（文件或粘贴）…',self.batch_import_well_headers)
                menu.addSeparator()
            if well:
                menu.addAction('编辑井信息与手动录入…',lambda wname=well:self.edit_well_info(wname,initial_tab=0))
                menu.addAction('编辑 / 录入地层分层…',lambda wname=well:self.edit_well_info(wname,initial_tab=2))
                menu.addSeparator()
            menu.addAction('导入测井曲线…' if well else '批量导入井与测井曲线…',lambda wname=well:self.w.library.import_files(well=wname))
            menu.addAction('导出该井测井曲线…' if well else '批量导出井测井曲线…',lambda wname=well:self.export_well_curves(preselect_wells=[wname] if wname else None))
            menu.addAction('导入地层分层 (Tops)…' if well else '批量导入地层分层 (Tops)…',lambda wname=well:self.import_well_formations(well=wname))
            menu.addAction('导入实测压力点…',lambda wname=well:self.w.library.import_files(well=wname,measured=True))
            menu.addAction('导入井口坐标…',lambda wname=well:self.w.library.import_spatial('coordinates',wname))
            menu.addAction('导入井轨迹…',lambda wname=well:self.w.library.import_spatial('trajectory',wname))
            menu.addAction('提取井旁地震道…',lambda wname=well:self.open_well_extraction(wname))
            if well:
                menu.addAction('应用时深关系…',lambda wname=well:self.apply_well_time_depth(wname))
                menu.addAction('井震曲线对比…',lambda wname=well:self.open_well_seismic(wname))
            menu.addSeparator();menu.addAction('选择训练井与曲线',lambda:self.show_page('training'))
            menu.addAction('批量井预测与验证',lambda:self.show_page('well_prediction'));menu.addSeparator()
            menu.addAction('传统压力预测',lambda wname=well:self.open_traditional_for_well(wname))
            menu.addAction('测井岩石物理建模…',lambda wname=well:self.open_rock_physics_for_well(wname,tab='modeling'))
            menu.addAction('储层与 AVO 分析…',lambda wname=well:self.open_rock_physics_for_well(wname,tab='avo'))
            menu.addAction('1D盆地模拟…',lambda wname=well:self.open_basin_for_well(wname))
            menu.addAction('井震空间匹配设置…',self.well_matching_settings)
        if record.get('group')=='1D盆地模拟':
            menu.addAction('新建独立盆模井…',self.create_standalone_basin_well)
            menu.addAction('从 Excel 导入新盆模井…',self.import_basin_excel_as_well)
            menu.addAction('载入基准测试井样例',self.load_benchmark_basin_well)
            menu.addSeparator()
            menu.addAction('打开 1D 盆地模拟工作台',lambda:self.show_page('basin_modeling'))
            menu.addAction('默认物理参数设置…',lambda:(self.show_page('basin_modeling'),self.w.basin_modeling.open_default_parameters_dialog()))
            menu.addAction('模型原理与计算过程查看…',lambda:(self.show_page('basin_modeling'),self.w.basin_modeling.open_model_principles_dialog()))
        if record.get('basin_well'):
            bw=record['basin_well'];sec=record.get('basin_section','')
            menu.addAction('打开 1D 盆地模拟',lambda wname=bw,s=sec:self.open_basin_for_well(wname,s))
            menu.addAction('默认物理参数设置…',lambda wname=bw:(self.open_basin_for_well(wname,''),self.w.basin_modeling.open_default_parameters_dialog()))
            if record.get('basin_standalone'):
                menu.addAction('重命名盆模井…',lambda wname=bw:self.rename_basin_well(wname))
        if record.get('group')=='地震输入':
            menu.addAction('导入地震体 SEG-Y…',self.import_seismic)
            menu.addAction('预测属性与道头设置…',lambda:self.show_page('well_curves','seismic'))
        if record.get('seismic_source'):
            menu.addAction('提取平面属性…',lambda:self.open_plane_extraction(record['path']))
            menu.addAction('显示底图 / 拉剖面',lambda:self.open_map_source(record['path']))
            menu.addAction('地震属性与道头设置…',lambda:self.edit_seismic_source(record))
            for kind,title in (('density','用作预测密度体'),('impedance','用作预测波阻抗体')):
                menu.addAction(title,lambda k=kind,p=record['path']:self.assign_prediction_source(k,p))
        if record.get('result') in ('seismic_volume','seismic_trial'):
            menu.addAction('提取平面属性…',lambda:self.open_plane_extraction(record['path']))
            menu.addAction('显示底图 / 拉剖面',lambda:self.open_map_source(record['path']))
            menu.addAction('层位切片与井震对比…',lambda:self.open_pressure_tools(record['path']))
        if record.get('group')=='层位':menu.addAction('导入层位…',self.w.catalog.add_horizon)
        if 'layer' in record or 'horizon' in record:
            menu.addAction('空间插值…',lambda:self.interpolate_horizon_object(record))
            report_path=self.w.slices.horizon_entries.get(record.get('layer'),{}).get('interpolation_report','')
            if 'horizon' in record and 0<=record['horizon']<len(self.w.catalog.horizons):report_path=self.w.catalog.horizons[record['horizon']].get('interpolation_report','')
            if report_path:menu.addAction('查看插值报告',lambda path=report_path:self.show_horizon_interpolation_report(path))
        if item is not None and not time_depth:menu.addAction('打开 / 管理',lambda rec=dict(record):self.open_record(rec))
        if record.get('path'):
            path=self.w.project.resolve(record['path'])
            menu.addAction('打开所在文件夹',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if path.is_dir() else path.parent))))
            menu.addAction('查看路径',lambda:QMessageBox.information(self.w,'对象路径',str(path)))
        if record.get('model'):
            menu.addAction('重命名…',lambda:self.rename_model(record['path']))
            menu.addAction('用于井预测',lambda:self.select_model(record['path'],'well_prediction'))
            menu.addAction('用于地震预测',lambda:self.select_model(record['path'],'seismic_prediction'))
            menu.addAction('查看训练图表',lambda:self.open_model_charts(record['path']))
        if 'curve' in record:
            menu.addAction('曲线属性',lambda:self.curve_properties(record))
            ref=next((c for w in self.w.library.wells if w['name']==well for c in w['curves'] if c['name']==record['curve']),{})
            if ref.get('method')=='well_seismic':menu.addAction('重命名井旁曲线…',lambda:self.rename_extracted_curve(record))
        from .project_removal import removable
        if removable(record):
            text='解除时深关系关联' if record.get('well_time_depth') else '移除引用（保留原始文件）'
            action=menu.addAction(text,lambda:self.remove_reference(record));action.setEnabled(self.w.process is None)

    def open_model_charts(self,path):
        try:self.w.charts.load_directory(self.w.project.resolve(path));self.show_page('charts')
        except Exception as exc:QMessageBox.warning(self.w,'无法查看训练图表',str(exc))

    def model_paths(self):
        paths=[r['path'] for r in self.results if r['artifact']=='final_model']
        paths += [self.w.bundle_path.text().strip(), self.w.seismic_bundle.text().strip()]
        return list(dict.fromkeys(str(self.w.project.resolve(path)) for path in paths if path))

    def model_label(self,path):
        from .model_names import model_info
        key=str(self.w.project.resolve(path));info=model_info(key)
        t_curve=info.get('target_curve','Pp');t_unit=info.get('target_unit','')
        t_tag=f"{t_curve} ({t_unit})" if t_unit else t_curve
        return f"{self.model_aliases.get(key,info['name'])} [{info['algorithm']} · {t_tag}]"+('（试算）' if info['smoke'] else '')

    def refresh_model_choices(self,*_):
        paths=self.model_paths()
        for choice,edit in ((self.w.well_model_choice,self.w.bundle_path),(self.w.seismic_model_choice,self.w.seismic_bundle)):
            current=str(self.w.project.resolve(edit.text().strip())) if edit.text().strip() else ''
            entries=[('请选择项目模型','')]+[(self.model_label(path),path) for path in paths]
            if entries != [(choice.itemText(i),choice.itemData(i)) for i in range(choice.count())]:
                choice.blockSignals(True);choice.clear()
                for label,path in entries:
                    choice.addItem(label,path);choice.setItemData(choice.count()-1,path,Qt.ItemDataRole.ToolTipRole)
                choice.blockSignals(False)
            choice.blockSignals(True);choice.setCurrentIndex(max(0,choice.findData(current)));choice.blockSignals(False)
        if hasattr(self.w,'well_prediction'):
            self.w.well_prediction.update_model_target_info(self.w.bundle_path.text())
        if hasattr(self.w,'update_seismic_model_hint'):
            self.w.update_seismic_model_hint()

    def select_model(self,path,page):
        edit=self.w.bundle_path if resolve_page(page)==PAGE_INDEX['well_prediction'] else self.w.seismic_bundle
        edit.setText(str(self.w.project.resolve(path)));self.show_page(page)

    def rename_model(self,path):
        from .model_names import model_info
        key=str(self.w.project.resolve(path));old=self.model_aliases.get(key,model_info(key)['name'])
        name,ok=QInputDialog.getText(self.w,'重命名模型','模型显示名称（不改变模型目录）',text=old)
        if not ok:return
        name=name.strip()
        if not name or len(name)>100 or any(ord(c)<32 for c in name):
            QMessageBox.warning(self.w,'名称无效','请输入 1～100 个字符的名称，不含换行等控制字符。');return
        if any(name.casefold()==self.model_aliases.get(other,model_info(other)['name']).casefold() for other in self.model_paths() if other!=key):
            QMessageBox.warning(self.w,'名称重复','项目中已有同名模型，请使用其他名称。');return
        previous=dict(self.model_aliases);self.model_aliases[key]=name
        try:self.persist_workspace()
        except OSError as exc:
            self.model_aliases=previous;QMessageBox.warning(self.w,'名称未保存',str(exc));return
        self.signature=None;self.refresh_tree();self.w.status.setText('模型已重命名：'+name)

    def export_well_curves(self,preselect_wells=None,preselect_curves=None):
        if not self.w.library.wells:
            QMessageBox.information(self.w,'暂无可导出的井','请先导入井与测井曲线后再执行批量导出。')
            return
        from .well_export_dialog import WellCurveExportDialog
        from .ui_style import cleanup_dialog
        dlg=WellCurveExportDialog(
            self.w.project,
            self.w.library.wells,
            parent=self.w,
            preselect_wells=preselect_wells,
            preselect_curves=preselect_curves,
        )
        try:
            if dlg.exec()==QDialog.DialogCode.Accepted and dlg.last_result:
                res=dlg.last_result
                self.w.status.setText(f"已导出 {len(res['exported_wells'])} 口井、{len(res['files'])} 个文件（共 {res['total_rows']} 行）。")
        finally:
            cleanup_dialog(dlg)

    def open_traditional_for_well(self,well):
        self.show_page('traditional')
        if well:self.w.traditional.analysis_well.setCurrentText(well)

    def open_rock_physics_for_well(self,well='',tab='modeling'):
        self.show_page('rock_physics')
        rp=self.w.rock_physics
        if well:
            wf=rp.workflow
            if wf.well.findText(well)<0:
                wf.refresh_library()
            idx=wf.well.findText(well)
            if idx>=0:
                wf.well.setCurrentIndex(idx)
        if tab=='avo':
            rp.workflow_tabs.setCurrentWidget(rp.reservoir_avo)
            rp.reservoir_avo.refresh_available_sources()
            if well:
                # Prefer latest saved well rock physics result matching this well; fallback to live preview.
                combo=rp.reservoir_avo.source_combo
                chosen=0
                for i in range(1,combo.count()):
                    if well in combo.itemText(i):
                        chosen=i
                        break
                combo.setCurrentIndex(chosen)
                rp.reservoir_avo.load_selected_source()
        else:
            rp.workflow_tabs.setCurrentWidget(rp.workflow)

    def open_basin_for_well(self,well='',section=''):
        self.show_page('basin_modeling')
        if well:
            self.w.basin_modeling.open_well(well,section=section,create_if_missing=True)
        elif section:
            self.w.basin_modeling.select_section(section)

    def create_standalone_basin_well(self):
        self.show_page('basin_modeling')
        self.w.basin_modeling.create_new_well_interactive()

    def load_benchmark_basin_well(self):
        self.show_page('basin_modeling')
        self.w.basin_modeling.load_benchmark_preset()

    def import_basin_excel_as_well(self):
        self.show_page('basin_modeling')
        path,_=QFileDialog.getOpenFileName(self.w,'导入 1D 盆地模拟输入 Excel',str(self.w.project.path.parent),'Excel 文件 (*.xlsx *.xlsm)')
        if not path:return
        default_name=Path(path).stem
        name,ok=QInputDialog.getText(self.w,'新盆模井名称','井名：',text=default_name)
        name=name.strip()
        if not ok or not name:return
        try:
            self.w.basin_modeling.open_well(name,section='',create_if_missing=True)
            self.w.basin_modeling.import_excel(path,target_well=name)
            self.w.basin_modeling.save_current_well_to_project(emit_signal=True)
        except Exception as exc:
            QMessageBox.warning(self.w,'导入 Excel 失败',str(exc))

    def rename_basin_well(self,old_name):
        new_name,ok=QInputDialog.getText(self.w,'重命名盆模井','新井名：',text=old_name)
        new_name=new_name.strip()
        if not ok or not new_name or new_name==old_name:return
        try:
            self.w.basin_modeling.rename_well(old_name,new_name)
        except Exception as exc:
            QMessageBox.warning(self.w,'重命名失败',str(exc))

    def open_pressure_tools(self,path):
        self.show_page('seismic_slices');self.w.slices.result_dir.setText(str(self.w.project.resolve(path)));self.w.slices.load_result()

    def plot_curve_objects(self,records,overlay=False):
        if not records:return
        names={record['well'] for record in records}
        if len(names)!=1:
            QMessageBox.information(self.w,'选择同一口井','请先选择同一口井下的多条曲线；跨井对比后续单独提供。');return
        name=next(iter(names));well=next((well for well in self.w.library.wells if well['name']==name),None)
        if well is None:return
        curves={curve['name']:curve for curve in well['curves']};selected=list(dict.fromkeys(record['curve'] for record in records))
        if any(key not in curves for key in selected):
            QMessageBox.information(self.w,'曲线已更新','部分曲线已移除，请重新选择。');return
        self.show_page('well_curves');self.curve_viewer.show_curves(name,[curves[key] for key in selected],overlay=overlay)

    def interpolate_horizon_object(self,record):
        self.show_page('seismic_slices')
        if 'layer' in record:self.w.slices.open_horizon_interpolation(record['layer'])
        elif 'horizon' in record:
            config=dict(self.w.catalog.horizons[record['horizon']]);config['path']=str(self.w.project.resolve(config['path']))
            self.w.slices.open_horizon_interpolation(config=config)

    def show_horizon_interpolation_report(self,path):
        try:
            report=json.loads(self.w.project.resolve(path).read_text(encoding='utf-8'))
            unit='线号网格距离' if report['coordinates']=='lines' else '地震 XY 坐标单位'
            lines=[f'层位：{report["names"][0]}',f'方法：线性插值；最大跨度：{report["max_span"]:g}（{unit}）',f'原始点：{report["original_points"]}',f'本次新增插值点：{report["new_interpolated_points"]}',f'当前插值点合计：{report["interpolated_points"]}',f'原始点凸包外未填：{report["outside_convex_hull"]}',f'超过跨度限制未填：{report["span_rejected"]}',f'剩余无层位时间的道：{report["remaining_unmapped_points"]}','统计范围：整个当前压力成果的已有地震道；缺道不参与插值。','原始点不变，不插值压力；本版不自动识别断层。',f'详细报告：{self.w.project.resolve(path)}']
            QMessageBox.information(self.w,'层位空间插值报告','\n'.join(lines))
        except Exception as exc:QMessageBox.warning(self.w,'无法读取插值报告',str(exc))

    def rename_extracted_curve(self,record):
        from copy import deepcopy
        from .config import RESERVED_FEATURES
        well=next((w for w in self.w.library.wells if w['name']==record['well']),None)
        if well is None:return
        ref=next((c for c in well['curves'] if c['name']==record['curve']),None)
        if ref is None or ref.get('method')!='well_seismic':return
        name,ok=QInputDialog.getText(self.w,'重命名井旁曲线','曲线名称',text=ref['name']);name=name.strip()
        if not ok or name==ref['name']:return
        if not name or name in RESERVED_FEATURES or name=='Depth' or any(c['name']==name for c in well['curves']):
            QMessageBox.information(self.w,'名称不可用','名称不能为空、重复或使用系统保留名称。');return
        old=deepcopy(self.w.library.wells);state=deepcopy(self.well_seismic_state);previous=ref['name'];ref['name']=name
        prefs=self.well_seismic_state.get('wells',{}).get(well['name'],{})
        prefs['curves']=[name if n==previous else n for n in prefs.get('curves',[])]
        for source in prefs.get('sources',{}).values():
            if source.get('pair')==previous:source['pair']=name
        try:self.persist_workspace();self.w.library.refresh()
        except Exception as exc:
            self.w.library.wells=old;self.well_seismic_state=state;self.w.library.refresh();QMessageBox.warning(self.w,'重命名未保存',str(exc))

    def curve_properties(self,record):
        well=next((well for well in self.w.library.wells if well['name']==record['well']),None)
        if well is None:return
        ref=next((ref for ref in well['curves'] if ref['name']==record['curve']),None)
        if ref is None:return
        lines=[f'井名：{well["name"]}',f'曲线：{ref["name"]}',f'源列：{ref["column"]}',f'源单位：{ref.get("unit") or "未填写"}',f'深度列：{ref["depth_column"]}（{ref["depth_unit"]}）',f'记录数：{ref.get("rows", "—")}',f'深度范围：{ref.get("depth_min", "—")} ～ {ref.get("depth_max", "—")} m',f'来源：{self.w.project.resolve(ref["path"])}','需要修改字段或单位时，可右键重新导入该曲线。']
        QMessageBox.information(self.w,'井曲线属性','\n'.join(lines))

    def remove_reference(self,record):
        from .project_removal import removable,snapshot,plan_removal,apply_removal
        from .config import Project
        import yaml
        w=self.w
        if not removable(record):return
        importing=any(getattr(panel,'worker',None) is not None for panel in (w.train_files,w.well_prediction.log_files,w.well_prediction.point_files))
        if w.process is not None or w.library.worker is not None or w.rock_physics.process is not None or w.basin_modeling.process is not None or importing:
            QMessageBox.information(w,'正在运行任务','请等待当前计算/导入完成，或先取消任务后再移除对象。');return
        if ('layer' in record or 'horizon' in record) and (w.slices.horizon_import_ids or w.slices.interpolation_ids):
            QMessageBox.information(w,'正在加载层位','请等待层位加载或插值结束后再移除。');return
        try:
            cfg,effects=plan_removal(snapshot(self),record,w.slices.horizon_entries)
            name=record.get('curve') or record.get('path') or record.get('well') or record.get('relation_id') or '当前时深设置'
            if record.get('plane_attribute'):name=next((r['name'] for r in self.plane_attributes if r['id']==record['plane_attribute']),name)
            elif record.get('section_view'):name=next((r['name'] for r in self.section_views if r['id']==record['section_view']),name)
            elif record.get('relation_id'):name=next((e['name'] for e in self.time_depth_relations if e['id']==record['relation_id']),name)
            elif record.get('well_time_depth'):name=record['well']+' 的时深关系关联'
            elif record.get('basin_root'):name='1D盆地模拟 · '+record.get('basin_well','')
            elif record.get('curve'):name=record['well']+' / '+record['curve']
            elif 'layer' in record:name='层位 '+w.slices.horizon_entries[record['layer']]['label']
            message='从项目移除以下对象？\n'+str(name)+'\n\n'+('\n'.join(effects['messages'])+'\n\n' if effects['messages'] else '')+'磁盘上的原始数据、模型和历史成果文件均保留。历史预测记录中的参数快照不变。'
            if QMessageBox.question(w,'移除项目引用',message,QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return
            temp=w.project.path.with_suffix('.yaml.tmp')
            temp.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8');temp.replace(w.project.path)
        except Exception as exc:QMessageBox.warning(w,'引用未移除',str(exc));return
        w.settings=cfg;w.project=Project(w.project.path,cfg)
        try:apply_removal(self,cfg,effects)
        except Exception as exc:
            QMessageBox.warning(w,'项目已保存，界面刷新失败','引用已从项目移除。请重新打开项目刷新界面。\n'+str(exc));return
        w.status.setText('引用已移除并保存；原始文件保留。')

    def toggle_auto_update_check(self, checked):
        from .preferences import load_preferences, save_preferences
        prefs = load_preferences()
        prefs['auto_check_updates'] = bool(checked)
        save_preferences(prefs)

    def open_user_data_dir(self):
        from .runtime import user_data_root
        path = user_data_root() / 'outputs'
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_github_releases(self):
        from .update_checker import RELEASES_PAGE_URL
        QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))

    def open_help_dialog(self):
        from .update_checker import HelpQuickstartDialog
        dialog = HelpQuickstartDialog(
            self.w,
            on_check_updates=lambda: self.check_for_updates(manual=True),
            on_open_data_dir=self.open_user_data_dir,
        )
        try:
            dialog.exec()
        finally:
            if hasattr(dialog, 'screen_guard'):
                dialog.screen_guard.detach()
            dialog.deleteLater()

    def maybe_auto_check_updates(self):
        from .update_checker import should_auto_check_updates
        if should_auto_check_updates():
            self.check_for_updates(manual=False)

    def check_for_updates(self, manual: bool = False):
        from .update_checker import UpdateCheckWorker
        if self.update_worker is not None and self.update_worker.isRunning():
            if manual:
                self.w.status.setText('正在后台检查 GitHub 最新版本，请稍候…')
            return
        self._manual_update_check = bool(manual)
        if manual:
            self.w.status.setText('正在连接 GitHub 检查最新版本…')
        worker = UpdateCheckWorker(self.w)
        worker.checked.connect(self._on_update_checked)
        worker.failed.connect(self._on_update_failed)
        worker.finished.connect(self._cleanup_update_worker)
        self.update_worker = worker
        worker.start()

    def _cleanup_update_worker(self):
        worker = self.update_worker
        self.update_worker = None
        if worker is not None:
            worker.deleteLater()

    def _on_update_checked(self, info):
        from . import __version__
        from .preferences import load_preferences
        from .update_checker import UpdateNotificationDialog, is_newer_version
        manual = self._manual_update_check
        prefs = load_preferences()
        if is_newer_version(info.version, __version__):
            if not manual and prefs.get('skipped_version') == info.version:
                return
            self.w.status.setText(f'发现新版本 {info.tag_name}（当前 v{__version__}）')
            dialog = UpdateNotificationDialog(info, current_version=__version__, parent=self.w)
            try:
                dialog.exec()
            finally:
                if hasattr(dialog, 'screen_guard'):
                    dialog.screen_guard.detach()
                dialog.deleteLater()
            if hasattr(self, 'auto_update_action'):
                self.auto_update_action.setChecked(bool(load_preferences().get('auto_check_updates', True)))
        elif manual:
            self.w.status.setText(f'当前已是最新版本 v{__version__}。')
            QMessageBox.information(
                self.w,
                '已是最新版本',
                f'当前版本 v{__version__} 已是 GitHub 最新正式版本（最新：{info.tag_name}）。',
            )

    def _on_update_failed(self, message: str):
        if self._manual_update_check:
            self.w.status.setText('检查更新失败（网络不可用或超时）。')
            QMessageBox.information(
                self.w,
                '无法检查更新',
                f'暂时无法连接 GitHub 获取版本信息（若当前为内网/离线环境属正常现象）：\n{message}',
            )

    def stop_update_worker(self):
        worker = getattr(self, 'update_worker', None)
        if worker is not None:
            if worker.isRunning():
                worker.requestInterruption()
                worker.quit()
                worker.wait(800)
            self.update_worker = None

    def open_logs_dir(self):
        from .crash_handler import logs_dir
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir())))

    def export_diagnostic_package(self):
        from datetime import datetime
        from .crash_handler import export_diagnostic_bundle
        from . import __version__
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        default_name = f'PressurePrediction_v{__version__}_diag_{stamp}.zip'
        start_dir = str(self.w.project.path.parent / default_name)
        path, _ = QFileDialog.getSaveFileName(self.w, '导出诊断包（不含井曲线与地震数据）', start_dir, 'ZIP (*.zip)')
        if not path:
            return
        try:
            saved = export_diagnostic_bundle(path, window=self.w)
            self.w.status.setText(f'已导出诊断包：{saved}')
            QMessageBox.information(
                self.w,
                '诊断包已导出',
                f'已生成不包含测井曲线与地震数据的诊断包：\n{saved}\n\n遇到问题时可将此压缩包发给维护者排查。',
            )
        except Exception as exc:
            QMessageBox.warning(self.w, '导出诊断包失败', str(exc))

    def create_new_well(self):
        from .well_editors import NewWellDialog
        dialog = NewWellDialog(self.w, self.w.library.well_names())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            vals = dialog.values()
        finally:
            dialog.screen_guard.detach()
            dialog.deleteLater()
        try:
            self.w.library.create_well(vals['name'], wellhead=vals['wellhead'] or None, notes=vals['notes'])
            if vals['wellhead'].get('x') is not None and vals['wellhead'].get('y') is not None:
                self._sync_manual_wellhead_asset(vals['name'], vals['wellhead'])
            self.persist_workspace()
            self.signature = None
            self.refresh_tree()
            self.w.status.setText(f"已新建井：{vals['name']}（可右键继续录入或导入测井、地层、实测压力与坐标）。")
        except Exception as exc:
            QMessageBox.warning(self.w, '无法新建井', str(exc))

    def batch_import_well_headers(self):
        from .config import FEATURES
        from .well_header_import import WellHeaderImportDialog
        from .well_library import merge_wells
        from .ui_style import cleanup_dialog
        dlg = WellHeaderImportDialog(self.w, self.w.library.well_names())
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            records = dlg.imported_wells()
        finally:
            cleanup_dialog(dlg)
        if not records:
            return
        try:
            existing_names = set(self.w.library.well_names())
            incoming = []
            last_xy_well = None
            for rec in records:
                wname = rec['name']
                wh = dict(rec.get('wellhead') or {})
                entry = {'name': wname, 'curves': [], '_training_default': False}
                if wh:
                    entry['wellhead'] = wh
                if rec.get('notes'):
                    entry['notes'] = rec['notes']
                incoming.append(entry)
                if wh.get('x') is not None and wh.get('y') is not None:
                    last_xy_well = (wname, wh)
            prev_wells = self.w.library.checked(self.w.library.well_list)
            prev_features = self.w.library.checked(self.w.library.feature_list) or list(FEATURES)
            self.w.library.wells = merge_wells(self.w.library.wells, incoming)
            self.w.library.active = True
            self.w.library.refresh(prev_wells, prev_features)
            if last_xy_well is not None:
                self._sync_manual_wellhead_asset(last_xy_well[0], last_xy_well[1])
            self.persist_workspace()
            self.signature = None
            self.refresh_tree()
            new_cnt = sum(1 for r in records if r['name'] not in existing_names)
            upd_cnt = len(records) - new_cnt
            self.w.status.setText(f"批量井头导入完成：新建 {new_cnt} 口井、更新 {upd_cnt} 口井。")
        except Exception as exc:
            QMessageBox.warning(self.w, '批量建井失败', str(exc))

    def _sync_manual_wellhead_asset(self, well_name: str, wellhead: dict):
        import csv
        from .spatial_table import DEFAULT_IMPORT
        out_dir = self.w.project.resolve(self.w.settings.get('output_dir', 'outputs'))
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = (out_dir / 'manual_wellheads.csv').resolve()
        rows_by_well = {}
        for wobj in self.w.library.wells:
            wh = wobj.get('wellhead') or {}
            if wh.get('x') is not None and wh.get('y') is not None:
                rows_by_well[wobj['name']] = (float(wh['x']), float(wh['y']))
        if wellhead.get('x') is not None and wellhead.get('y') is not None:
            rows_by_well[well_name] = (float(wellhead['x']), float(wellhead['y']))
        if not rows_by_well:
            return
        with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['well', 'X', 'Y'])
            for wn, (xv, yv) in rows_by_well.items():
                writer.writerow([wn, f'{xv:g}', f'{yv:g}'])
        asset = dict(
            path=str(csv_path),
            kind='coordinates',
            columns={'well': 'well', 'x': 'X', 'y': 'Y'},
            well_name='',
            table_import=dict(DEFAULT_IMPORT),
            trajectory_mode='xy',
            depth_unit='m',
            relative=False,
            angle_unit='deg',
            initial_segment='require_zero',
            wells=list(rows_by_well.keys()),
        )
        existing = next((a for a in self.w.catalog.assets if a.get('kind') == 'coordinates' and Path(self.w.project.resolve(a['path'])).resolve() == csv_path), None)
        if existing is not None:
            existing.update(asset)
        else:
            self.w.catalog.assets.append(asset)
        self.w.catalog.refresh()

    def _save_manual_measured_pressure(self, well_name: str, points: list[tuple[float, float]]):
        import csv
        import re
        from .well_library import merge_wells
        if not points:
            return
        out_dir = self.w.project.resolve(self.w.settings.get('output_dir', 'outputs'))
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[^0-9A-Za-z_\u4e00-\u9fff-]+', '_', well_name).strip('_') or 'well'
        csv_path = (out_dir / f'manual_pressure_{safe}.csv').resolve()
        with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['well', 'Depth', 'Pp'])
            for z_val, p_val in points:
                writer.writerow([well_name, f'{z_val:g}', f'{p_val:g}'])
        ref = dict(
            name='实测压力',
            column='Pp',
            unit='MPa',
            depth_column='Depth',
            depth_unit='m',
            path=str(csv_path),
            well_column='well',
            well_value=well_name,
            role='measurement',
            rows=len(points),
            depth_min=float(min(z for z, _ in points)),
            depth_max=float(max(z for z, _ in points)),
        )
        self.w.library.wells = merge_wells(self.w.library.wells, [dict(name=well_name, curves=[ref])])

    def _read_existing_measured_points(self, well_obj: dict) -> list[tuple[float, float]]:
        import pandas as pd
        from .config import unit_factor
        from .data import read_table
        ref = next((c for c in well_obj.get('curves', []) if c.get('role') == 'measurement'), None)
        if ref is None:
            return []
        try:
            path = self.w.project.resolve(ref['path'])
            if not path.is_file():
                return []
            raw = read_table(path, dtype={ref['well_column']: 'string'} if ref.get('well_column') else None, import_options=ref.get('import_options'))
            if ref.get('well_column'):
                raw = raw.loc[raw[ref['well_column']].astype('string').str.strip().eq(ref.get('well_value', well_obj['name'])).fillna(False)]
            z = pd.to_numeric(raw[ref['depth_column']], errors='coerce') * unit_factor('Depth', ref['depth_unit'])
            p = pd.to_numeric(raw[ref['column']], errors='coerce') * unit_factor('Pp', ref.get('unit', 'MPa'))
            valid = z.notna() & p.notna()
            return [(float(zi), float(pi)) for zi, pi in zip(z[valid], p[valid])]
        except Exception:
            return []

    def edit_well_info(self, well_name: str, *, initial_tab: int = 0):
        from .well_editors import WellInfoEditorDialog
        well_obj = self.w.library.get_well(well_name)
        if well_obj is None:
            return
        measured_pts = self._read_existing_measured_points(well_obj)
        dialog = WellInfoEditorDialog(
            self.w,
            well_obj,
            existing_names=self.w.library.well_names(),
            initial_tab=initial_tab,
            measured_points=measured_pts,
            on_sync_to_basin=self.w.basin_modeling.sync_formations_from_project_well,
            on_pull_from_basin=self.w.basin_modeling.extract_formations_for_project_well,
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            res = dialog.result_payload()
        finally:
            dialog.screen_guard.detach()
            dialog.deleteLater()

        old_name = res['old_name']
        new_name = res['name']
        well_obj['name'] = new_name
        well_obj['wellhead'] = res['wellhead']
        well_obj['notes'] = res['notes']
        well_obj['formations'] = res['formations']
        if old_name != new_name:
            for curve in well_obj.get('curves', []):
                if not curve.get('well_column'):
                    curve['well_value'] = new_name
            if old_name in self.w.basin_modeling.wells and new_name not in self.w.basin_modeling.wells:
                bcfg = self.w.basin_modeling.wells.pop(old_name)
                bcfg['well_name'] = new_name
                self.w.basin_modeling.wells[new_name] = bcfg
                if self.w.basin_modeling.active_well == old_name:
                    self.w.basin_modeling.active_well = new_name
        if res['sync_map'] and res['wellhead'].get('x') is not None and res['wellhead'].get('y') is not None:
            self._sync_manual_wellhead_asset(new_name, res['wellhead'])
        if res['measured_points']:
            self._save_manual_measured_pressure(new_name, res['measured_points'])
        self.w.library.refresh()
        self.persist_workspace()
        self.signature = None
        self.refresh_tree()
        if hasattr(self, 'curve_viewer') and any(d.get('well') in (old_name, new_name) for d in self.curve_viewer.datasets):
            self.curve_viewer.draw_tracks()
        self.w.status.setText(f'已保存井 {new_name} 的信息与地层分层（{len(res["formations"])} 层）。')

    def import_well_formations(self, well: str = '', file_path: str | Path | None = None):
        from .well_editors import FormationImportDialog
        from .well_library import merge_wells
        dialog = None
        try:
            dialog = FormationImportDialog(
                self.w,
                file_path,
                forced_well=well,
                existing_wells=self.w.library.well_names(),
                start_dir=str(self.w.project.path.parent),
            )
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            grouped = getattr(dialog, 'result_formations', {})
        except Exception as exc:
            QMessageBox.warning(self.w, '无法导入地层分层', str(exc))
            return
        finally:
            if dialog is not None:
                if hasattr(dialog, 'screen_guard'):
                    dialog.screen_guard.detach()
                dialog.deleteLater()

        incoming = [dict(name=wname, curves=[], formations=fms) for wname, fms in grouped.items()]
        self.w.library.wells = merge_wells(self.w.library.wells, incoming)
        self.w.library.active = True
        self.w.library.refresh()
        self.persist_workspace()
        self.signature = None
        self.refresh_tree()
        if hasattr(self, 'curve_viewer') and any(d.get('well') in grouped for d in self.curve_viewer.datasets):
            self.curve_viewer.draw_tracks()
        total_layers = sum(len(v) for v in grouped.values())
        self.w.status.setText(f'已导入 {len(grouped)} 口井共 {total_layers} 条地层分层记录（可在测井曲线窗口叠加显示或同步至 1D 盆地模拟）。')
