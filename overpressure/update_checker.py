"""Non-blocking GitHub Releases update checker and Help/Quick-Start dialogs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

try:
    from PySide6.QtCore import Qt, QThread, QUrl, Signal
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QHBoxLayout,
        QLabel,
        QPlainTextEdit,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
        QHeaderView,
        QAbstractItemView,
    )
    from .ui_style import WindowBoundsGuard
    _HAS_QT = True
except ImportError:
    _HAS_QT = False

from . import __version__
from .preferences import load_preferences, save_preferences

GITHUB_REPO = "GeoHydrocarbon/Pressure-prediction-software"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases"


@dataclass
class ReleaseInfo:
    version: str
    tag_name: str
    name: str
    body: str
    html_url: str
    published_at: str = ""
    download_url: str = ""
    asset_name: str = ""
    asset_size_bytes: int = 0


def parse_version(version_text: str) -> tuple[int, ...]:
    """Parse semantic version string like ``v0.21.0`` or ``0.20.1`` into integer tuple."""
    cleaned = str(version_text or "").strip().lstrip("vV")
    # Strip pre-release or build metadata suffix
    core = re.split(r"[-+]", cleaned, maxsplit=1)[0]
    parts = [int(m) for m in re.findall(r"\d+", core)]
    return tuple(parts) if parts else (0,)


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True when ``latest`` is strictly greater than ``current``."""
    lat = list(parse_version(latest))
    cur = list(parse_version(current))
    width = max(len(lat), len(cur))
    lat.extend([0] * (width - len(lat)))
    cur.extend([0] * (width - len(cur)))
    return tuple(lat) > tuple(cur)


def parse_release_payload(payload: dict[str, Any]) -> ReleaseInfo:
    tag = str(payload.get("tag_name", "") or "").strip()
    version = tag.lstrip("vV") or str(payload.get("name", "") or "").strip()
    html_url = str(payload.get("html_url", "") or RELEASES_PAGE_URL)
    body = str(payload.get("body", "") or "").strip()
    published = str(payload.get("published_at", "") or "")[:10]

    download_url = ""
    asset_name = ""
    asset_size = 0
    assets = payload.get("assets") or []
    if isinstance(assets, list):
        # Prefer Windows binary ZIP over source archive
        ranked = []
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name", "") or "")
            url = str(asset.get("browser_download_url", "") or "")
            size = int(asset.get("size", 0) or 0)
            if not url:
                continue
            low = name.lower()
            score = 0
            if low.endswith(".zip") and "source" not in low:
                score += 10
            if "win" in low or "windows" in low:
                score += 5
            if "cpu" in low:
                score += 2
            ranked.append((score, name, url, size))
        if ranked:
            ranked.sort(key=lambda item: item[0], reverse=True)
            _, asset_name, download_url, asset_size = ranked[0]

    return ReleaseInfo(
        version=version,
        tag_name=tag or f"v{version}",
        name=str(payload.get("name", "") or tag or version),
        body=body or "（该版本未填写详细更新说明，可前往 GitHub 发布页查看。）",
        html_url=html_url,
        published_at=published,
        download_url=download_url,
        asset_name=asset_name,
        asset_size_bytes=asset_size,
    )


def fetch_latest_release(
    timeout: float = 5.0,
    api_url: str = RELEASES_API_URL,
) -> ReleaseInfo:
    """Query GitHub Releases API for the latest published release."""
    req = Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"OverpressureSoftware/{__version__}",
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not payload.get("tag_name"):
        raise ValueError("GitHub Release 接口返回数据不完整")
    return parse_release_payload(payload)


def should_auto_check_updates(custom_prefs_path=None) -> bool:
    if os.environ.get("OVERPRESSURE_DISABLE_UPDATE_CHECK") == "1":
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return False
    prefs = load_preferences(custom_prefs_path)
    return bool(prefs.get("auto_check_updates", True))


if _HAS_QT:
    class UpdateCheckWorker(QThread):
        """Background thread that queries GitHub Releases without blocking the GUI."""

        checked = Signal(object)  # ReleaseInfo
        failed = Signal(str)

        def __init__(self, parent=None, *, timeout: float = 5.0, api_url: str = RELEASES_API_URL):
            super().__init__(parent)
            self._timeout = float(timeout)
            self._api_url = api_url

        def run(self) -> None:
            try:
                info = fetch_latest_release(timeout=self._timeout, api_url=self._api_url)
                self.checked.emit(info)
            except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                self.failed.emit(str(exc))


    class UpdateNotificationDialog(QDialog):
        """Clean dialog announcing a newer GitHub Release with direct download & skip options."""

        def __init__(
            self,
            info: ReleaseInfo,
            *,
            current_version: str = __version__,
            prefs_path=None,
            parent: QWidget | None = None,
        ):
            super().__init__(parent)
            self._info = info
            self._prefs_path = prefs_path
            self.setWindowTitle("发现新版本")
            self.resize(560, 440)

            root = QVBoxLayout(self)
            root.setContentsMargins(14, 12, 14, 12)
            root.setSpacing(10)

            headline = QLabel(f"发现新版本 {info.tag_name}（当前版本 v{current_version}）")
            headline.setStyleSheet("font-size: 15px; font-weight: 700; color: #1E3A5F;")
            root.addWidget(headline)

            meta_parts = [f"发布仓库：{GITHUB_REPO}"]
            if info.published_at:
                meta_parts.append(f"发布日期：{info.published_at}")
            if info.asset_name and info.asset_size_bytes > 0:
                size_mb = info.asset_size_bytes / (1024 * 1024)
                meta_parts.append(f"安装包：{info.asset_name}（{size_mb:.1f} MB）")
            meta = QLabel("  ·  ".join(meta_parts))
            meta.setWordWrap(True)
            meta.setStyleSheet("color: #475569; font-size: 11px;")
            root.addWidget(meta)

            notes_label = QLabel("更新内容：")
            notes_label.setStyleSheet("font-weight: 600;")
            root.addWidget(notes_label)

            self.notes_box = QPlainTextEdit()
            self.notes_box.setReadOnly(True)
            self.notes_box.setPlainText(info.body)
            root.addWidget(self.notes_box, 1)

            prefs = load_preferences(prefs_path)
            self.auto_check_cb = QCheckBox("启动软件时自动检查 GitHub 新版本（离线时自动静默跳过）")
            self.auto_check_cb.setChecked(bool(prefs.get("auto_check_updates", True)))
            self.auto_check_cb.toggled.connect(self._save_auto_check)
            root.addWidget(self.auto_check_cb)

            btn_row = QHBoxLayout()
            self.skip_btn = QPushButton("跳过此版本")
            self.skip_btn.clicked.connect(self._skip_version)
            btn_row.addWidget(self.skip_btn)
            btn_row.addStretch()

            if info.download_url:
                self.download_btn = QPushButton("直接下载安装包")
                self.download_btn.setProperty("role", "primary")
                self.download_btn.clicked.connect(self._open_download)
                btn_row.addWidget(self.download_btn)

            self.release_btn = QPushButton("打开 GitHub 发布页")
            if not info.download_url:
                self.release_btn.setProperty("role", "primary")
            self.release_btn.clicked.connect(self._open_release_page)
            btn_row.addWidget(self.release_btn)

            close_btn = QPushButton("稍后提醒")
            close_btn.clicked.connect(self.accept)
            btn_row.addWidget(close_btn)
            root.addLayout(btn_row)

            self.screen_guard = WindowBoundsGuard(self)

        def _save_auto_check(self, checked: bool) -> None:
            prefs = load_preferences(self._prefs_path)
            prefs["auto_check_updates"] = bool(checked)
            save_preferences(prefs, self._prefs_path)

        def _skip_version(self) -> None:
            prefs = load_preferences(self._prefs_path)
            prefs["skipped_version"] = self._info.version
            save_preferences(prefs, self._prefs_path)
            self.accept()

        def _open_download(self) -> None:
            QDesktopServices.openUrl(QUrl(self._info.download_url))
            self.accept()

        def _open_release_page(self) -> None:
            QDesktopServices.openUrl(QUrl(self._info.html_url))
            self.accept()


    class HelpQuickstartDialog(QDialog):
        """Unified quick-start guide, keyboard shortcuts reference, and About dialog."""

        def __init__(self, parent: QWidget | None = None, *, on_check_updates=None, on_open_data_dir=None):
            super().__init__(parent)
            self.setWindowTitle("使用帮助与快捷键速查")
            self.resize(680, 520)

            root = QVBoxLayout(self)
            root.setContentsMargins(12, 12, 12, 12)
            root.setSpacing(8)

            tabs = QTabWidget()

            guide = QPlainTextEdit()
            guide.setReadOnly(True)
            guide.setPlainText(
                "超压预测与盆地模拟桌面工作站 · 快速上手流程\n"
                "==================================================\n\n"
                "1. 导入数据（也可直接将 .xlsx / .csv / .sgy / project.yaml 拖入主窗口）：\n"
                "   • 井与测井曲线、实测压力点 → 左侧「项目对象」树统一管理，支持顶部搜索框即时筛选。\n"
                "   • 地震体 SEG-Y / 井口坐标 / 井轨迹 / 层位 → 在「项目底图 Map」联动展示和任意线拉剖面。\n\n"
                "2. 超压预测三大路径：\n"
                "   • 机器学习预测：在「模型训练」选择 MLP（物理约束）/ XGBoost / 随机森林 / 梯度提升 → 井预测与验证 → 三维地震体预测。\n"
                "   • 传统压力预测：正常压实趋势线标定（支持图上取两点）+ Eaton 法压力计算。\n"
                "   • 1D 盆地模拟：埋藏史、瞬态热史（支持 3 种实测 Ro/BHT 约束反演）、Burnham'89 生排烃、欠压实+生烃增压 1D 超压演化，并可一键将模拟曲线注册回项目井库与实测/Eaton/ML 同图对比。\n\n"
                "3. 统一科研绘图与高清出图（默认 ≥ 300 DPI）：\n"
                "   • 所有绘图窗口共享「字体/样式…」弹窗：内置中文汇报/英文期刊等预设，支持一键「应用到所有已打开图件」，且原地修改保留当前缩放与纵横比。\n"
                "   • 所有绘图窗口均支持「复制图片」（300+ DPI 直贴 Word/PPT）及鼠标悬停实时读数。\n"
                "   • 1D 盆地模拟数据表支持从 Excel 框选后 Ctrl+V 块粘贴、Ctrl+C 复制及多步 Ctrl+Z 撤销。\n"
            )
            tabs.addTab(guide, "快速上手")

            shortcuts = [
                ("Ctrl + N", "新建项目"),
                ("Ctrl + O", "打开项目"),
                ("Ctrl + S", "保存项目设置"),
                ("Ctrl + Shift + S", "项目另存为"),
                ("Ctrl + 1", "切换到井曲线浏览器"),
                ("Ctrl + 5", "切换到成果图表"),
                ("Ctrl + 6", "切换到地震切片"),
                ("Ctrl + M", "打开 / 聚焦项目底图 Map"),
                ("Ctrl + F", "聚焦左侧「项目对象」搜索框"),
                ("Ctrl + Shift + C", "复制当前活动图件到剪贴板（≥ 300 DPI）"),
                ("Ctrl + C / Ctrl + V", "盆地模拟参数表与 Excel 互粘多行多列数据"),
                ("Ctrl + Z / Ctrl + Y", "盆地模拟参数表撤销 / 重做编辑"),
            ]
            tbl = QTableWidget(len(shortcuts), 2)
            tbl.setHorizontalHeaderLabels(["快捷键", "功能说明"])
            tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            tbl.verticalHeader().hide()
            tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            for row_idx, (key, desc) in enumerate(shortcuts):
                tbl.setItem(row_idx, 0, QTableWidgetItem(key))
                tbl.setItem(row_idx, 1, QTableWidgetItem(desc))
            tabs.addTab(tbl, "快捷键一览")

            about_widget = QWidget()
            about_lay = QVBoxLayout(about_widget)
            about_lay.setContentsMargins(14, 14, 14, 14)
            about_lay.setSpacing(10)
            about_title = QLabel(f"超压预测与盆地模拟工作站  v{__version__}")
            about_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #1E3A5F;")
            about_lay.addWidget(about_title)
            about_text = QLabel(
                f"GitHub 开源仓库：{GITHUB_REPO}\n"
                "集成功能：多井测井管理、井震联动与三维体切片、机器学习超压预测（含物理约束 MLP 与树模型）、"
                "传统正常压实/Eaton 预测、岩石物理建模与 1D 盆地模拟（埋藏史/热史/Ro-BHT 反演/生排烃/古超压）。\n\n"
                "版本更新机制：联网时启动自动静默查询 GitHub Releases 最新版本；内网或离线环境自动静默跳过。"
            )
            about_text.setWordWrap(True)
            about_lay.addWidget(about_text)

            action_row = QHBoxLayout()
            repo_btn = QPushButton("访问 GitHub 仓库")
            repo_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL)))
            action_row.addWidget(repo_btn)
            if on_check_updates is not None:
                upd_btn = QPushButton("立即检查更新")
                upd_btn.setProperty("role", "primary")
                upd_btn.clicked.connect(on_check_updates)
                action_row.addWidget(upd_btn)
            if on_open_data_dir is not None:
                dir_btn = QPushButton("打开用户数据目录")
                dir_btn.clicked.connect(on_open_data_dir)
                action_row.addWidget(dir_btn)
            action_row.addStretch()
            about_lay.addLayout(action_row)
            about_lay.addStretch()
            tabs.addTab(about_widget, "关于与更新")

            root.addWidget(tabs, 1)

            footer = QHBoxLayout()
            footer.addStretch()
            close_btn = QPushButton("关闭")
            close_btn.clicked.connect(self.accept)
            footer.addWidget(close_btn)
            root.addLayout(footer)

            self.screen_guard = WindowBoundsGuard(self)
