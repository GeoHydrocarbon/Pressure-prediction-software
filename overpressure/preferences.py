"""Lightweight persistent user preferences for the desktop workstation.

Stores non-project workstation settings (recent projects, update-check options,
custom plot style presets, and last export folder) in a single UTF-8 JSON file
under ``user_data_root() / "outputs" / "app_preferences.json"``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runtime import user_data_root

MAX_RECENT_PROJECTS = 10

_DEFAULT_PREFERENCES: dict[str, Any] = {
    "auto_check_updates": True,
    "skipped_version": "",
    "recent_projects": [],
    "custom_plot_presets": {},
    "last_export_dir": "",
}


def preferences_path(custom_path: Path | str | None = None) -> Path:
    if custom_path is not None:
        return Path(custom_path)
    return user_data_root() / "outputs" / "app_preferences.json"


def load_preferences(custom_path: Path | str | None = None) -> dict[str, Any]:
    path = preferences_path(custom_path)
    data = dict(_DEFAULT_PREFERENCES)
    data["recent_projects"] = []
    data["custom_plot_presets"] = {}
    if not path.is_file():
        return data
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data.update(raw)
    except (OSError, ValueError, TypeError):
        return data
    if not isinstance(data.get("recent_projects"), list):
        data["recent_projects"] = []
    if not isinstance(data.get("custom_plot_presets"), dict):
        data["custom_plot_presets"] = {}
    data["auto_check_updates"] = bool(data.get("auto_check_updates", True))
    data["skipped_version"] = str(data.get("skipped_version", "") or "")
    data["last_export_dir"] = str(data.get("last_export_dir", "") or "")
    return data


def save_preferences(data: dict[str, Any], custom_path: Path | str | None = None) -> Path:
    path = preferences_path(custom_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return path


def add_recent_project(project_path: Path | str, custom_path: Path | str | None = None) -> list[str]:
    """Insert ``project_path`` at the top of the recent-projects list (deduplicated)."""
    try:
        resolved = str(Path(project_path).resolve())
    except OSError:
        resolved = str(project_path)
    prefs = load_preferences(custom_path)
    items = [str(p) for p in prefs.get("recent_projects", []) if str(p) and str(p).lower() != resolved.lower()]
    items.insert(0, resolved)
    items = items[:MAX_RECENT_PROJECTS]
    prefs["recent_projects"] = items
    save_preferences(prefs, custom_path)
    return items


def clear_recent_projects(custom_path: Path | str | None = None) -> None:
    prefs = load_preferences(custom_path)
    prefs["recent_projects"] = []
    save_preferences(prefs, custom_path)
