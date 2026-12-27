"""Periodic project autosave snapshots and unclean-exit crash recovery."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml

from . import __version__
from .runtime import user_data_root


def autosave_dir(custom_dir: Path | str | None = None) -> Path:
    if custom_dir is not None:
        folder = Path(custom_dir)
    elif getattr(sys, "frozen", False):
        folder = user_data_root() / "autosave"
    else:
        folder = user_data_root() / "outputs" / "autosave"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _project_key(project_path: Path | str) -> str:
    resolved = str(Path(project_path).resolve())
    digest = hashlib.sha1(resolved.encode("utf-8", errors="replace")).hexdigest()[:10]
    stem = Path(project_path).stem or "project"
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:32]
    return f"{safe}_{digest}"


def autosave_paths(project_path: Path | str, custom_dir: Path | str | None = None) -> tuple[Path, Path]:
    base = autosave_dir(custom_dir) / _project_key(project_path)
    return base.with_suffix(".autosave.yaml"), base.with_suffix(".meta.json")


def write_autosave(project_path: Path | str, settings: dict[str, Any], custom_dir: Path | str | None = None) -> Path:
    """Atomically write an autosave snapshot for ``project_path``."""
    snap_path, meta_path = autosave_paths(project_path, custom_dir)
    tmp_snap = snap_path.with_suffix(".tmp")
    tmp_meta = meta_path.with_suffix(".tmp")
    tmp_snap.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp_snap.replace(snap_path)
    meta = {
        "project_path": str(Path(project_path).resolve()),
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "version": __version__,
    }
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return snap_path


def find_recovery_snapshot(project_path: Path | str, custom_dir: Path | str | None = None) -> dict[str, Any] | None:
    """Return a valid unclean-exit autosave snapshot if one exists for ``project_path``."""
    snap_path, meta_path = autosave_paths(project_path, custom_dir)
    if not snap_path.is_file():
        return None
    try:
        proj = Path(project_path).resolve()
        if proj.is_file() and snap_path.stat().st_mtime + 1.0 < proj.stat().st_mtime:
            # Project file was explicitly saved more recently than the autosave snapshot.
            return None
        settings = yaml.safe_load(snap_path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or settings.get("schema_version") != 1:
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        return {"path": snap_path, "meta": meta, "settings": settings}
    except Exception:
        return None


def clear_autosave(project_path: Path | str, custom_dir: Path | str | None = None) -> None:
    """Remove any autosave files for ``project_path`` after a normal save or clean exit."""
    snap_path, meta_path = autosave_paths(project_path, custom_dir)
    for path in (snap_path, meta_path):
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass
