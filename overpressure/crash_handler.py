"""Global exception handling, rotating error logs, and privacy-safe diagnostic export."""
from __future__ import annotations

from datetime import datetime
import faulthandler
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
from typing import Any, Callable
import zipfile

from . import __version__
from .runtime import user_data_root

MAX_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB rotating threshold

_dialog_open = False
_last_popup_sig: tuple[str, str] | None = None
_last_popup_closed_at: float = 0.0
_DUPLICATE_POPUP_COOLDOWN_S = 10.0
_prev_excepthook = None
_prev_thread_hook = None
_fault_log_stream = None


def logs_dir(custom_dir: Path | str | None = None) -> Path:
    if custom_dir is not None:
        folder = Path(custom_dir)
    elif getattr(sys, "frozen", False):
        folder = user_data_root() / "logs"
    else:
        folder = user_data_root() / "outputs" / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def error_log_path(custom_dir: Path | str | None = None) -> Path:
    return logs_dir(custom_dir) / "app_errors.log"


def native_crash_log_path(custom_dir: Path | str | None = None) -> Path:
    return logs_dir(custom_dir) / "native_crash.log"


def enable_native_faulthandler(log_dir: Path | str | None = None) -> Path | None:
    """Enable Python faulthandler to record Python stacks on native C++/Qt segfaults/aborts."""
    global _fault_log_stream
    path = native_crash_log_path(log_dir)
    _rotate_if_needed(path)
    try:
        stream = path.open("a", encoding="utf-8", errors="replace")
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        stream.write(
            f"\n--- session start {stamp} version={__version__} "
            f"python={sys.version.split()[0]} os={platform.platform()} ---\n"
        )
        stream.flush()
        faulthandler.enable(file=stream, all_threads=True)
        old = _fault_log_stream
        _fault_log_stream = stream
        if old is not None and old is not stream:
            try:
                old.close()
            except OSError:
                pass
        return path
    except Exception:
        return None


def _rotate_if_needed(path: Path) -> None:
    try:
        if path.is_file() and path.stat().st_size >= MAX_LOG_BYTES:
            backup = path.with_name(path.name + ".1")
            if backup.exists():
                backup.unlink()
            path.replace(backup)
    except OSError:
        pass


def log_exception(
    exc_type,
    exc_value,
    exc_tb,
    *,
    context: str = "",
    log_dir: Path | str | None = None,
) -> Path:
    """Append a structured UTF-8 traceback entry to the rotating error log."""
    path = error_log_path(log_dir)
    _rotate_if_needed(path)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    header = (
        f"\n================ {stamp} ================\n"
        f"version={__version__} frozen={bool(getattr(sys, 'frozen', False))} "
        f"python={sys.version.split()[0]} os={platform.platform()}\n"
    )
    if context:
        header += f"context={context}\n"
    try:
        with path.open("a", encoding="utf-8", errors="replace") as stream:
            stream.write(header)
            stream.write(tb_text)
    except OSError:
        pass
    return path


def _show_friendly_error(exc_type, exc_value, exc_tb, log_path: Path, parent_getter: Callable[[], Any] | None = None) -> None:
    global _dialog_open, _last_popup_sig, _last_popup_closed_at
    if _dialog_open:
        return
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return
    sig = (exc_type.__name__, str(exc_value).strip())
    now = time.monotonic()
    # Prevent timer-driven identical exceptions from trapping the user in an unclosable popup loop.
    if sig == _last_popup_sig and (now - _last_popup_closed_at) < _DUPLICATE_POPUP_COOLDOWN_S:
        return
    try:
        from PySide6.QtCore import QCoreApplication, QThread
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    # Never open a Qt dialog directly from a background worker thread.
    if QThread.currentThread() is not QCoreApplication.instance().thread():
        return
    _dialog_open = True
    try:
        parent = None
        if callable(parent_getter):
            try:
                parent = parent_getter()
            except Exception:
                parent = None
        if parent is None:
            parent = app.activeWindow()
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("操作发生未预期异常")
        summary = str(exc_value).strip() or exc_type.__name__
        box.setText(f"程序在执行当前操作时遇到异常：\n{exc_type.__name__}: {summary}")
        box.setInformativeText(
            f"软件已自动记录详细错误日志，不会直接闪退。你可以继续保存当前项目，或通过「帮助 → 导出诊断包…」将日志发给维护者排查。\n\n日志文件：{log_path}"
        )
        box.setDetailedText("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.exec()
    finally:
        _last_popup_sig = sig
        _last_popup_closed_at = time.monotonic()
        _dialog_open = False


def disable_native_faulthandler() -> None:
    """Disable native faulthandler and close its log file stream cleanly."""
    global _fault_log_stream
    try:
        faulthandler.disable()
    except Exception:
        pass
    stream = _fault_log_stream
    _fault_log_stream = None
    if stream is not None:
        try:
            stream.close()
        except OSError:
            pass


def install_global_exception_hook(
    parent_getter: Callable[[], Any] | None = None,
    *,
    show_dialog: bool = True,
    log_dir: Path | str | None = None,
    enable_faulthandler: bool | None = None,
):
    """Install sys.excepthook and threading.excepthook to prevent silent crashes."""
    global _prev_excepthook, _prev_thread_hook
    if _prev_excepthook is None:
        _prev_excepthook = sys.excepthook
    if _prev_thread_hook is None:
        _prev_thread_hook = getattr(threading, "excepthook", None)

    def _sys_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            if _prev_excepthook is not None:
                _prev_excepthook(exc_type, exc_value, exc_tb)
            return
        log_path = log_exception(exc_type, exc_value, exc_tb, context="main_thread", log_dir=log_dir)
        try:
            sys.stderr.write("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        except OSError:
            pass
        if show_dialog:
            _show_friendly_error(exc_type, exc_value, exc_tb, log_path, parent_getter=parent_getter)

    def _thread_hook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        thread_name = getattr(getattr(args, "thread", None), "name", "worker")
        log_exception(args.exc_type, args.exc_value, args.exc_traceback, context=f"thread:{thread_name}", log_dir=log_dir)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
    if enable_faulthandler is True or (enable_faulthandler is None and log_dir is None):
        enable_native_faulthandler(log_dir=log_dir)
    return _sys_hook


def export_diagnostic_bundle(
    target_zip: Path | str,
    *,
    window=None,
    log_dir: Path | str | None = None,
) -> Path:
    """Create a privacy-safe diagnostic ZIP (system metadata + logs + sanitized counts, zero user data)."""
    from .modules.catalog import PAGE_KEYS
    from .preferences import load_preferences

    out_path = Path(target_zip).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    info: dict[str, Any] = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "software_version": __version__,
        "frozen": bool(getattr(sys, "frozen", False)),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }

    task_log_text = ""
    if window is not None:
        try:
            idx = int(window.pages.currentIndex()) if hasattr(window, "pages") else -1
            info["active_page"] = PAGE_KEYS[idx] if 0 <= idx < len(PAGE_KEYS) else str(idx)
            wells = getattr(getattr(window, "library", None), "wells", []) or []
            info["project_counts"] = {
                "wells": len(wells),
                "total_curves": sum(len(w.get("curves") or []) for w in wells),
                "total_formations": sum(len(w.get("formations") or []) for w in wells),
                "horizons": len(getattr(getattr(window, "catalog", None), "horizons", []) or []),
            }
            if hasattr(window, "log") and hasattr(window.log, "toPlainText"):
                raw_log = window.log.toPlainText()
                task_log_text = raw_log[-50000:] if len(raw_log) > 50000 else raw_log
        except Exception as exc:
            info["window_inspect_error"] = str(exc)

    prefs = load_preferences()
    sanitized_prefs = {
        "auto_check_updates": bool(prefs.get("auto_check_updates", True)),
        "skipped_version": str(prefs.get("skipped_version", "")),
        "recent_project_count": len(prefs.get("recent_projects") or []),
        "custom_plot_preset_names": sorted((prefs.get("custom_plot_presets") or {}).keys()),
    }

    folder = logs_dir(log_dir)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("system_info.json", json.dumps(info, ensure_ascii=False, indent=2))
        zf.writestr("preferences_sanitized.json", json.dumps(sanitized_prefs, ensure_ascii=False, indent=2))
        if task_log_text:
            zf.writestr("task_log.txt", task_log_text)
        for pattern in ("app_errors.log*", "native_crash.log*"):
            for log_file in sorted(folder.glob(pattern)):
                if log_file.is_file():
                    zf.write(log_file, f"logs/{log_file.name}")
    return out_path
