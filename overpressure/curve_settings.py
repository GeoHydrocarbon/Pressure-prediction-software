"""Per-curve track assignment and explicit line/point styles."""
from copy import deepcopy
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QTableWidget,QTableWidgetItem,
    QSpinBox,QDoubleSpinBox,QComboBox,QPushButton,QColorDialog,QDialogButtonBox,QHeaderView,QGroupBox,QWidget)
from .flow_layout import FlowLayout
from .ui_style import WindowBoundsGuard

DEFAULT_FORMATION_WIDTH = 0.25
DEFAULT_TRACK_WIDTH = 1.00

KINDS=[('线','line'),('点','points'),('线＋点','both')]
LINES=[('实线','-'),('虚线','--'),('点划线','-.'),('点线',':')]
MARKERS=[('圆形','o'),('方形','s'),('上三角','^'),('下三角','v'),('菱形','D'),('加号','+'),('叉号','x'),('星形','*')]


class CurveSettingsDialog(QDialog):
    def __init__(self,parent,rows,*,track_widths=None,formation_width=None,show_formation_width=False):
        super().__init__(parent)
        self.setWindowTitle('分道与曲线样式');self.resize(1120,650)
        self.rows=deepcopy(rows)
        self._show_formation_width=bool(show_formation_width)
        self._formation_width_val=float(formation_width) if formation_width is not None else DEFAULT_FORMATION_WIDTH
        self._track_width_cache={int(k):float(v) for k,v in (track_widths or {}).items()}
        self._track_width_spins={}
        self.formation_width_spin=None
        layout=QVBoxLayout(self)
        hint=QLabel('相同道号的曲线叠加，不同道号独立显示；道号从左到右排列。例如 AC=1、密度=2、预测压力=3、实测压力=3。\n每条曲线可独立选择线、点或线＋点；下方可精确设置地层分层列及各测井道相对宽度（与画布拖动分隔线保持同步）。')
        hint.setWordWrap(True);layout.addWidget(hint)
        self.table=QTableWidget(len(rows),9)
        self.table.setHorizontalHeaderLabels(['曲线','道号','绘制方式','线颜色','线型','线宽（pt）','点颜色','点形状','点大小（pt）'])
        self.table.verticalHeader().hide();self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.setAlternatingRowColors(True)
        self.controls=[]
        for index,row in enumerate(rows):
            name=QTableWidgetItem(row['name']);name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(index,0,name)
            track=QSpinBox();track.setRange(1,max(1,len(rows)));track.setValue(row['track'])
            track.valueChanged.connect(lambda *_:self._rebuild_width_controls())
            kind=self.combo(KINDS,row['kind']);color=self.color_button(row['color'])
            line=self.combo(LINES,row['linestyle']);width=self.number(.1,12,row['linewidth'])
            point_color=self.color_button(row['marker_color']);marker=self.combo(MARKERS,row['marker'])
            size=self.number(1,40,row['markersize'])
            controls=dict(track=track,kind=kind,color=color,linestyle=line,linewidth=width,
                          marker_color=point_color,marker=marker,markersize=size)
            self.controls.append(controls)
            for col,key in enumerate(controls,1):self.table.setCellWidget(index,col,controls[key])
            kind.currentIndexChanged.connect(lambda _,r=index:self.update_enabled(r))
            self.update_enabled(index)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        for col in range(1,9):self.table.setColumnWidth(col,110 if col in (3,6) else 100)
        layout.addWidget(self.table,1)

        width_box=QGroupBox('各道相对宽度（与画布拖动分隔线同步）')
        width_outer=QVBoxLayout(width_box);width_outer.setSpacing(6)
        self.width_flow_host=QWidget()
        self.width_flow=FlowLayout()
        self.width_flow.setContentsMargins(2,2,2,2)
        self.width_flow.setSpacing(12)
        self.width_flow_host.setLayout(self.width_flow)
        width_outer.addWidget(self.width_flow_host)
        reset_row=QHBoxLayout();reset_row.setContentsMargins(0,0,0,0)
        width_note=QLabel('数值为各道相对宽度比例（例如地层列默认 0.25，曲线道默认 1.00；画布拖线后此处数值会自动更新）。')
        width_note.setStyleSheet('color:#475569;font-size:12px;')
        reset_row.addWidget(width_note,1)
        self.reset_widths_btn=QPushButton('恢复默认道宽')
        self.reset_widths_btn.clicked.connect(self._reset_default_widths)
        reset_row.addWidget(self.reset_widths_btn)
        width_outer.addLayout(reset_row)
        layout.addWidget(width_box)
        self._rebuild_width_controls()

        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确定')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        self.screen_guard=WindowBoundsGuard(self)

    def _capture_current_widths(self):
        if self.formation_width_spin is not None:
            self._formation_width_val=float(self.formation_width_spin.value())
        for track_no,spin in self._track_width_spins.items():
            self._track_width_cache[int(track_no)]=float(spin.value())

    def _rebuild_width_controls(self):
        self._capture_current_widths()
        while self.width_flow.count():
            item=self.width_flow.takeAt(0)
            w=item.widget()
            if w is not None:w.deleteLater()
        self._track_width_spins={}
        self.formation_width_spin=None

        def _make_pair(label_text,low,high,step,val):
            cell=QWidget()
            row_l=QHBoxLayout(cell);row_l.setContentsMargins(0,0,0,0);row_l.setSpacing(6)
            lbl=QLabel(label_text)
            spin=QDoubleSpinBox();spin.setRange(low,high);spin.setSingleStep(step);spin.setDecimals(2);spin.setValue(val)
            spin.setFixedWidth(78)
            row_l.addWidget(lbl);row_l.addWidget(spin)
            self.width_flow.addWidget(cell)
            return spin

        if self._show_formation_width:
            self.formation_width_spin=_make_pair('地层分层列:',0.08,2.00,0.05,self._formation_width_val)

        groups={}
        for row,controls in zip(self.rows,self.controls):
            t=int(controls['track'].value())
            groups.setdefault(t,[]).append(row['name'])
        for track_no in sorted(groups):
            names=groups[track_no]
            summary=' / '.join(names[:2])+('…' if len(names)>2 else '')
            val=self._track_width_cache.get(track_no,DEFAULT_TRACK_WIDTH)
            spin=_make_pair(f'第 {track_no} 道 ({summary}):',0.15,5.00,0.10,val)
            self._track_width_spins[track_no]=spin

    def _reset_default_widths(self):
        if self.formation_width_spin is not None:
            self.formation_width_spin.setValue(DEFAULT_FORMATION_WIDTH)
        for spin in self._track_width_spins.values():
            spin.setValue(DEFAULT_TRACK_WIDTH)

    def track_widths(self):
        self._capture_current_widths()
        return {int(t):round(float(spin.value()),2) for t,spin in sorted(self._track_width_spins.items())}

    def formation_width(self):
        self._capture_current_widths()
        return round(float(self._formation_width_val),2)

    @staticmethod
    def combo(options,current):
        box=QComboBox()
        for label,value in options:box.addItem(label,value)
        box.setCurrentIndex(max(0,box.findData(current)))
        return box

    @staticmethod
    def number(low,high,value):
        spin=QDoubleSpinBox();spin.setRange(low,high);spin.setDecimals(1);spin.setValue(value)
        return spin

    def color_button(self,value):
        button=QPushButton();self.set_color(button,value)
        def choose():
            color=QColorDialog.getColor(QColor(button.property('curveColor')),self,'选择曲线颜色')
            if color.isValid():self.set_color(button,color.name())
        button.clicked.connect(choose)
        return button

    @staticmethod
    def set_color(button,value):
        button.setProperty('curveColor',value);button.setText(value)
        button.setStyleSheet(f'QPushButton {{ border: 2px solid {value}; }}')

    def update_enabled(self,row):
        controls=self.controls[row];kind=controls['kind'].currentData()
        for key in ('color','linestyle','linewidth'):controls[key].setEnabled(kind!='points')
        for key in ('marker_color','marker','markersize'):controls[key].setEnabled(kind!='line')

    def values(self):
        rows=deepcopy(self.rows)
        for row,controls in zip(rows,self.controls):
            for key,widget in controls.items():
                row[key]=(widget.currentData() if isinstance(widget,QComboBox) else
                          widget.property('curveColor') if isinstance(widget,QPushButton) else widget.value())
        return rows
