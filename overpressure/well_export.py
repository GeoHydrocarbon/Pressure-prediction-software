"""Batch export of selected wells and well curves in CSV, Excel, or LAS 2.0 formats."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import CANONICAL_UNITS, UNITS, unit_factor
from .data import read_table


EXPORT_FORMAT_CHOICES: tuple[tuple[str, str], ...] = (
    ("per_well_csv", "每口井一个 CSV 文件（推荐，保存至文件夹）"),
    ("per_well_xlsx", "每口井一个 Excel 文件 (.xlsx，保存至文件夹)"),
    ("merged_csv", "合并为单个多井 CSV 文件 (.csv)"),
    ("merged_xlsx_sheets", "合并为单个 Excel 文件（每井一个工作表 .xlsx）"),
    ("per_well_las", "每口井一个标准 LAS 2.0 文件 (.las，保存至文件夹)"),
)

ALIGN_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("union", "精确深度并集（推荐，保留所有原始点、不做插值）"),
    ("intersection", "仅保留共同深度点（交集，无空值）"),
    ("anchor_exact", "按首条选中曲线的深度网格精确匹配"),
)


def sanitize_filename(name: str, fallback: str = "well") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", str(name or "").strip()).strip(". ")
    return cleaned[:100] or fallback


def sanitize_sheet_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[\\/*?:\[\]]+", "_", str(name or "").strip()).strip("'")[:31] or "Well"
    candidate = base
    idx = 2
    while candidate.casefold() in used:
        suffix = f"_{idx}"
        candidate = base[: 31 - len(suffix)] + suffix
        idx += 1
    used.add(candidate.casefold())
    return candidate


def list_exportable_curves(
    wells: Sequence[Mapping[str, Any]],
    selected_wells: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Summarize exportable depth-domain curves across wells (ordered by appearance)."""
    sel_set = set(selected_wells) if selected_wells is not None else None
    by_name: dict[str, dict[str, Any]] = {}
    for well in wells:
        wname = str(well.get("name", ""))
        if sel_set is not None and wname not in sel_set:
            continue
        seen_in_well: set[str] = set()
        for ref in well.get("curves", []):
            cname = str(ref.get("name", "")).strip()
            if not cname or cname == "Depth" or ref.get("axis_domain") == "time":
                continue
            if cname in seen_in_well:
                continue
            seen_in_well.add(cname)
            rec = by_name.get(cname)
            if rec is None:
                rec = {
                    "name": cname,
                    "unit": str(ref.get("unit") or ""),
                    "role": str(ref.get("role") or "curve"),
                    "well_count": 0,
                    "wells": [],
                }
                by_name[cname] = rec
            if not rec["unit"] and ref.get("unit"):
                rec["unit"] = str(ref.get("unit"))
            rec["well_count"] += 1
            rec["wells"].append(wname)
    return list(by_name.values())


def _resolve_path(project: Any, raw_path: str) -> Path:
    if project is not None and hasattr(project, "resolve"):
        return Path(project.resolve(raw_path)).resolve()
    return Path(raw_path).resolve()


def _load_curve_series(
    project: Any,
    well_name: str,
    ref: Mapping[str, Any],
    table_cache: dict[tuple[str, str], pd.DataFrame],
    *,
    canonical_units: bool = True,
) -> tuple[pd.Series, str]:
    """Read one depth-domain curve into a Series indexed by rounded depth (m)."""
    path = _resolve_path(project, str(ref["path"]))
    import_opts = ref.get("import_options")
    cache_key = (str(path), json.dumps(import_opts or {}, sort_keys=True, ensure_ascii=False))
    if cache_key not in table_cache:
        well_col = ref.get("well_column")
        dtype = {well_col: "string"} if well_col else None
        table_cache[cache_key] = read_table(path, dtype=dtype, import_options=import_opts)
    raw = table_cache[cache_key]
    if ref.get("well_column"):
        target_val = str(ref.get("well_value", well_name)).strip()
        mask = raw[ref["well_column"]].astype("string").str.strip().eq(target_val).fillna(False)
        raw = raw.loc[mask]
    if raw.empty:
        return pd.Series(dtype=float), str(ref.get("unit") or "")

    depth_col = str(ref.get("depth_column") or "Depth")
    depth_unit = str(ref.get("depth_unit") or "m")
    z = pd.to_numeric(raw[depth_col], errors="coerce").to_numpy(dtype=float) * unit_factor("Depth", depth_unit)
    col_name = str(ref.get("column") or ref.get("name"))
    x = pd.to_numeric(raw[col_name], errors="coerce").to_numpy(dtype=float)

    unit = str(ref.get("unit") or "")
    if canonical_units:
        cname = str(ref.get("name") or "")
        physical = cname if cname in UNITS else next((k for k, u_opts in UNITS.items() if unit in u_opts), None)
        if physical and unit in UNITS[physical]:
            x = x * unit_factor(physical, unit)
            unit = CANONICAL_UNITS[physical]

    valid_z = np.isfinite(z) & (z >= 0.0)
    z = z[valid_z]
    x = x[valid_z]
    if len(z) == 0:
        return pd.Series(dtype=float), unit

    order = np.argsort(z, kind="stable")
    z_sorted = np.round(z[order], 6)
    x_sorted = x[order]
    ser = pd.Series(x_sorted, index=pd.Index(z_sorted, name="Depth"), dtype=float)
    if ser.index.duplicated().any():
        # Keep first finite value per depth, falling back to first occurrence
        ser = ser.groupby(level=0, sort=True).first()
    return ser, unit


def build_well_export_frame(
    project: Any,
    well: Mapping[str, Any],
    curve_names: Sequence[str],
    table_cache: dict[tuple[str, str], pd.DataFrame],
    *,
    align_mode: str = "union",
    canonical_units: bool = True,
    depth_min: float | None = None,
    depth_max: float | None = None,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Assemble an aligned depth DataFrame for one well and its selected curves."""
    well_name = str(well.get("name", ""))
    by_name = {
        str(c.get("name", "")): c
        for c in well.get("curves", [])
        if str(c.get("name", "")) != "Depth" and c.get("axis_domain") != "time"
    }
    series_map: dict[str, pd.Series] = {}
    units_map: dict[str, str] = {"Depth": "m"}
    warnings: list[str] = []

    for cname in curve_names:
        ref = by_name.get(cname)
        if ref is None:
            continue
        try:
            ser, unit = _load_curve_series(project, well_name, ref, table_cache, canonical_units=canonical_units)
        except Exception as exc:
            warnings.append(f"井 {well_name} 读取曲线 {cname} 失败：{exc}")
            continue
        if ser.empty:
            continue
        if depth_min is not None:
            ser = ser.loc[ser.index >= float(depth_min) - 1e-9]
        if depth_max is not None:
            ser = ser.loc[ser.index <= float(depth_max) + 1e-9]
        if ser.empty:
            continue
        series_map[cname] = ser
        units_map[cname] = unit

    if not series_map:
        return pd.DataFrame(), units_map, warnings

    ordered_names = [c for c in curve_names if c in series_map]
    indices = [series_map[c].index for c in ordered_names]
    if align_mode == "intersection":
        base_idx = indices[0]
        for idx in indices[1:]:
            base_idx = base_idx.intersection(idx)
        base_idx = base_idx.sort_values()
    elif align_mode == "anchor_exact":
        base_idx = indices[0].sort_values()
    else:
        base_idx = indices[0]
        for idx in indices[1:]:
            base_idx = base_idx.union(idx)
        base_idx = base_idx.sort_values()

    if len(base_idx) == 0:
        return pd.DataFrame(), units_map, warnings

    data: dict[str, Any] = {"Depth": base_idx.to_numpy(dtype=float)}
    for cname in curve_names:
        if cname in series_map:
            data[cname] = series_map[cname].reindex(base_idx).to_numpy(dtype=float)
        else:
            data[cname] = np.full(len(base_idx), np.nan, dtype=float)
            units_map.setdefault(cname, "")

    frame = pd.DataFrame(data)
    return frame, units_map, warnings


def _apply_null_marker(frame: pd.DataFrame, null_value: str) -> pd.DataFrame:
    if not null_value:
        return frame
    out = frame.copy()
    try:
        num_null = float(null_value)
        num_cols = [c for c in out.columns if c not in ("Well", "Depth")]
        for col in num_cols:
            out[col] = out[col].where(np.isfinite(out[col]), num_null)
        return out
    except ValueError:
        for col in out.columns:
            if col not in ("Well", "Depth"):
                out[col] = out[col].astype(object).where(pd.notna(out[col]), null_value)
        return out


def _write_csv_with_optional_units(
    path: Path,
    frame: pd.DataFrame,
    units_map: Mapping[str, str],
    *,
    include_unit_row: bool,
    null_value: str,
) -> None:
    prepared = _apply_null_marker(frame, null_value)
    if not include_unit_row:
        prepared.to_csv(path, index=False, encoding="utf-8-sig")
        return
    unit_row = pd.DataFrame(
        [[("" if col == "Well" else units_map.get(col, "")) for col in prepared.columns]],
        columns=prepared.columns,
    )
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        unit_row.to_csv(f, index=False, header=True)
        prepared.to_csv(f, index=False, header=False)


def _write_xlsx_sheet(
    writer: pd.ExcelWriter,
    sheet_name: str,
    frame: pd.DataFrame,
    units_map: Mapping[str, str],
    *,
    include_unit_row: bool,
    null_value: str,
) -> None:
    prepared = _apply_null_marker(frame, null_value)
    if not include_unit_row:
        prepared.to_excel(writer, sheet_name=sheet_name, index=False)
        return
    header_df = pd.DataFrame(
        [[("" if col == "Well" else units_map.get(col, "")) for col in prepared.columns]],
        columns=prepared.columns,
    )
    header_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    prepared.to_excel(writer, sheet_name=sheet_name, index=False, header=False, startrow=2)


def _write_las_file(
    path: Path,
    well_name: str,
    frame: pd.DataFrame,
    units_map: Mapping[str, str],
    *,
    null_value: str = "-999.25",
) -> None:
    try:
        null_num = float(null_value) if str(null_value).strip() else -999.25
    except ValueError:
        null_num = -999.25

    depths = frame["Depth"].to_numpy(dtype=float)
    strt = float(depths[0]) if len(depths) else 0.0
    stop = float(depths[-1]) if len(depths) else 0.0
    diffs = np.diff(depths)
    pos_diffs = diffs[diffs > 1e-9]
    if len(pos_diffs) and np.allclose(pos_diffs, pos_diffs[0], rtol=1e-4, atol=1e-5):
        step = float(pos_diffs[0])
    else:
        step = 0.0

    curve_cols = [c for c in frame.columns if c not in ("Well", "Depth")]
    lines = [
        "~Version Information",
        " VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP.                   NO : ONE LINE PER DEPTH STEP",
        "~Well Information",
        f" STRT.M         {strt:11.4f} : START DEPTH",
        f" STOP.M         {stop:11.4f} : STOP DEPTH",
        f" STEP.M         {step:11.4f} : STEP",
        f" NULL.          {null_num:11.4f} : NULL VALUE",
        f" WELL.          {well_name} : WELL NAME",
        "~Curve Information",
        " DEPT.M                     : 1  Depth",
    ]
    used_mnems = {"DEPT"}
    ascii_cols = ["Depth"]
    for idx, cname in enumerate(curve_cols, start=2):
        # Preserve ASCII mnemonics when clean; sanitize spaces/dots for LAS compliance
        mnem = re.sub(r"[\s.]+", "_", cname).strip("_") or f"CURVE_{idx}"
        base_m = mnem
        k = 2
        while mnem.upper() in used_mnems:
            mnem = f"{base_m}_{k}"
            k += 1
        used_mnems.add(mnem.upper())
        u_raw = str(units_map.get(cname, "") or "").replace(" ", "")
        lines.append(f" {mnem:<14s}.{u_raw:<10s} : {idx}  {cname}")
        ascii_cols.append(cname)

    lines.append("~Ascii")
    data_mat = frame[ascii_cols].to_numpy(dtype=float)
    for row in data_mat:
        vals = [f"{v:12.5f}" if np.isfinite(v) else f"{null_num:12.5f}" for v in row]
        lines.append(" " + " ".join(vals))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_well_curves(
    project: Any,
    wells: Sequence[Mapping[str, Any]],
    selected_wells: Sequence[str],
    selected_curves: Sequence[str],
    target: str | Path,
    *,
    export_format: str = "per_well_csv",
    align_mode: str = "union",
    canonical_units: bool = True,
    include_well_column: bool = True,
    include_unit_row: bool = False,
    null_value: str = "",
    depth_min: float | None = None,
    depth_max: float | None = None,
) -> dict[str, Any]:
    """Batch-export selected wells and curves to CSV, Excel, or LAS 2.0 files."""
    if not selected_wells:
        raise ValueError("请至少选择一口井。")
    curve_list = [str(c).strip() for c in selected_curves if str(c).strip() and str(c).strip() != "Depth"]
    if not curve_list:
        raise ValueError("请至少选择一条要导出的测井曲线。")
    if depth_min is not None and depth_max is not None and float(depth_min) > float(depth_max):
        raise ValueError("深度范围无效：起始深度不能大于终止深度。")
    if export_format not in {k for k, _ in EXPORT_FORMAT_CHOICES}:
        raise ValueError(f"不支持的导出格式：{export_format}")

    well_map = {str(w.get("name", "")): w for w in wells}
    target_path = Path(target).resolve()

    # Protect source files referenced by selected wells against accidental overwrite
    protected_sources: set[str] = set()
    for wname in selected_wells:
        well = well_map.get(wname)
        if not well:
            continue
        for ref in well.get("curves", []):
            if ref.get("path"):
                try:
                    protected_sources.add(str(_resolve_path(project, str(ref["path"]))).casefold())
                except OSError:
                    pass

    def _guard_output(out_file: Path) -> None:
        if str(out_file.resolve()).casefold() in protected_sources:
            raise ValueError(f"导出目标不能覆盖原始测井数据文件：{out_file.name}")

    table_cache: dict[tuple[str, str], pd.DataFrame] = {}
    well_frames: list[tuple[str, pd.DataFrame, dict[str, str]]] = []
    skipped_wells: list[tuple[str, str]] = []
    warnings: list[str] = []

    for wname in selected_wells:
        well = well_map.get(wname)
        if well is None:
            skipped_wells.append((wname, "井库中不存在该井"))
            continue
        frame, u_map, w_warns = build_well_export_frame(
            project,
            well,
            curve_list,
            table_cache,
            align_mode=align_mode,
            canonical_units=canonical_units,
            depth_min=depth_min,
            depth_max=depth_max,
        )
        warnings.extend(w_warns)
        if frame.empty:
            skipped_wells.append((wname, "无匹配的所选深度域曲线或指定深度范围内无有效数据"))
            continue
        well_frames.append((wname, frame, u_map))

    if not well_frames:
        detail = "；".join(f"{w}（{r}）" for w, r in skipped_wells[:5])
        raise ValueError(f"所选井中均没有可导出的有效曲线数据。{detail}")

    written_files: list[str] = []
    total_rows = 0

    if export_format in ("per_well_csv", "per_well_xlsx", "per_well_las"):
        target_path.mkdir(parents=True, exist_ok=True)
        used_stems: set[str] = set()
        ext = {"per_well_csv": ".csv", "per_well_xlsx": ".xlsx", "per_well_las": ".las"}[export_format]
        for wname, frame, u_map in well_frames:
            stem = sanitize_filename(wname)
            cand = stem
            idx = 2
            while cand.casefold() in used_stems:
                cand = f"{stem}_{idx}"
                idx += 1
            used_stems.add(cand.casefold())
            out_file = target_path / f"{cand}{ext}"
            _guard_output(out_file)
            out_df = frame.copy()
            if export_format != "per_well_las" and include_well_column:
                out_df.insert(0, "Well", wname)
            if export_format == "per_well_csv":
                _write_csv_with_optional_units(
                    out_file, out_df, u_map, include_unit_row=include_unit_row, null_value=null_value
                )
            elif export_format == "per_well_xlsx":
                with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
                    _write_xlsx_sheet(
                        writer,
                        sanitize_sheet_name(wname, set()),
                        out_df,
                        u_map,
                        include_unit_row=include_unit_row,
                        null_value=null_value,
                    )
            else:
                _write_las_file(out_file, wname, out_df, u_map, null_value=null_value or "-999.25")
            written_files.append(str(out_file))
            total_rows += len(out_df)

    elif export_format == "merged_csv":
        out_file = target_path if target_path.suffix.lower() == ".csv" else target_path.with_suffix(".csv")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        _guard_output(out_file)
        merged_units: dict[str, str] = {"Depth": "m"}
        parts = []
        for wname, frame, u_map in well_frames:
            sub = frame.copy()
            sub.insert(0, "Well", wname)
            parts.append(sub)
            for k, v in u_map.items():
                if v and not merged_units.get(k):
                    merged_units[k] = v
        merged = pd.concat(parts, ignore_index=True)
        _write_csv_with_optional_units(
            out_file, merged, merged_units, include_unit_row=include_unit_row, null_value=null_value
        )
        written_files.append(str(out_file))
        total_rows = len(merged)

    elif export_format == "merged_xlsx_sheets":
        out_file = target_path if target_path.suffix.lower() == ".xlsx" else target_path.with_suffix(".xlsx")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        _guard_output(out_file)
        used_sheets: set[str] = set()
        with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
            for wname, frame, u_map in well_frames:
                out_df = frame.copy()
                if include_well_column:
                    out_df.insert(0, "Well", wname)
                sheet = sanitize_sheet_name(wname, used_sheets)
                _write_xlsx_sheet(
                    writer, sheet, out_df, u_map, include_unit_row=include_unit_row, null_value=null_value
                )
                total_rows += len(out_df)
        written_files.append(str(out_file))

    return {
        "export_format": export_format,
        "exported_wells": [w for w, _, _ in well_frames],
        "skipped_wells": skipped_wells,
        "curves": curve_list,
        "files": written_files,
        "total_rows": int(total_rows),
        "warnings": warnings,
    }
