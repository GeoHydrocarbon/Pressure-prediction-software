"""Typed project drags; recipients decide which object kinds they can display."""
import json
from pathlib import Path
from PySide6.QtCore import Qt,QMimeData,QObject,QEvent
from PySide6.QtWidgets import QTreeWidget

MIME='application/x-pressure-project-objects'


class ProjectTree(QTreeWidget):
    def __init__(self,owner):
        super().__init__();self.owner=owner;self.setDragEnabled(True)
        self.setDragDropMode(QTreeWidget.DragDropMode.DragOnly);self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def mimeTypes(self):return [MIME]

    def mimeData(self,items):
        records=[item.data(0,Qt.ItemDataRole.UserRole) or {} for item in items]
        records=[r for r in records if r.get('plane_attribute') or r.get('section_view') or 'curve' in r]
        data=QMimeData()
        if records:data.setData(MIME,json.dumps(dict(project=str(self.owner.project.path.resolve()),records=records),ensure_ascii=False).encode('utf-8'))
        return data


def records_from(mime,owner):
    if not mime.hasFormat(MIME):return []
    try:
        value=json.loads(bytes(mime.data(MIME)))
        if str(Path(value['project']).resolve()).casefold()!=str(owner.project.path.resolve()).casefold():return []
        rows=value['records']
        return rows if isinstance(rows,list) and len(rows)<=256 and all(isinstance(r,dict) for r in rows) else []
    except (ValueError,TypeError,KeyError):return []


class ObjectDropFilter(QObject):
    def __init__(self,parent,owner,accepts,receive,targets):
        super().__init__(parent);self.owner=owner;self.accepts=accepts;self.receive=receive
        for target in targets:target.setAcceptDrops(True);target.installEventFilter(self)

    def eventFilter(self,target,event):
        if event.type() not in (QEvent.Type.DragEnter,QEvent.Type.DragMove,QEvent.Type.Drop):return False
        records=records_from(event.mimeData(),self.owner)
        if not records or not self.accepts(records):event.ignore();return True
        event.setDropAction(Qt.DropAction.CopyAction);event.accept()
        if event.type()==QEvent.Type.Drop:self.receive(records)
        return True
