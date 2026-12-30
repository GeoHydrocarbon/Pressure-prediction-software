"""Universal multi-format table & well-log reader for real-world oilfield data.

Supports:
- Excel (.xlsx, .xls) with sheet selection, arbitrary header/unit/data rows
- Delimited text (.csv, .txt, .dat, .asc) with auto/manual delimiter & encoding
- Forward / CIFLog text logs (STDEP/ENDEP/RLEV/CURVENAME + #) and #-prefixed headers (#DEPTH DT GR)
- Standard LAS 2.0 (.las) well log files (extracting ~Well, ~Curve units, ~Ascii data)
- Configurable null-value sentinels (e.g. -999.25, -9999) converted to NaN
- Optional uniform-step depth resampling and batch conversion to standard LAS 2.0
"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_NULL_SENTINELS: tuple[float, ...] = (-999.25, -999.0, -9999.0, -9999.25)

DEFAULT_UNIVERSAL_OPTIONS: dict[str, Any] = {
    "sheet_name": "",
    "header_row": 1,     # 1-based; 0 means no header (auto-generate Col1..ColN)
    "unit_row": 0,       # 1-based; 0 means no separate unit row
    "data_row": 2,       # 1-based first data row
    "delimiter": "auto", # auto | whitespace | \t | , | ; | |
    "encoding": "auto",  # auto | utf-8-sig | gb18030 | latin-1
    "null_values": "-999.25, -9999",
}


def is_las_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".las"


def is_excel_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in (".xlsx", ".xls")


def list_excel_sheets(path: str | Path) -> list[str]:
    p = Path(path)
    if not is_excel_file(p) or not p.is_file():
        return []
    try:
        if p.suffix.lower() == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
            try:
                return list(wb.sheetnames)
            finally:
                wb.close()
        xl = pd.ExcelFile(p)
        return list(xl.sheet_names)
    except Exception:
        return []


def _read_text_lines(path: Path, encoding: str = "auto", max_lines: int | None = None) -> tuple[list[str], str]:
    candidates = ("utf-8-sig", "gb18030", "latin-1") if encoding in ("", "auto", None) else (encoding, "utf-8-sig", "gb18030", "latin-1")
    last_err: Exception | None = None
    for enc in candidates:
        try:
            with path.open("r", encoding=enc, errors="strict") as f:
                if max_lines is None:
                    lines = [line.rstrip("\r\n") for line in f]
                else:
                    lines = []
                    for _ in range(max_lines):
                        ln = f.readline()
                        if not ln:
                            break
                        lines.append(ln.rstrip("\r\n"))
            return lines, enc
        except UnicodeDecodeError as exc:
            last_err = exc
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        lines = [line.rstrip("\r\n") for _, line in (zip(range(max_lines), f) if max_lines else enumerate(f))]
    return lines, "utf-8-sig"


def _parse_null_sentinels(spec: Any) -> list[float]:
    if spec is None:
        return []
    if isinstance(spec, (list, tuple, set)):
        out = []
        for item in spec:
            try:
                v = float(item)
                if np.isfinite(v):
                    out.append(v)
            except (TypeError, ValueError):
                pass
        return out
    text = str(spec).strip()
    if not text:
        return []
    out = []
    for part in re.split(r"[,，;\s]+", text):
        if not part:
            continue
        try:
            v = float(part)
            if np.isfinite(v):
                out.append(v)
        except ValueError:
            pass
    return out


def _detect_delimiter(sample_lines: list[str]) -> str:
    non_empty = [ln for ln in sample_lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty:
        return ","
    candidates = ["\t", ",", ";", "|"]
    best = None
    best_score = -1.0
    for sep in candidates:
        counts = [ln.count(sep) for ln in non_empty[:15]]
        if max(counts, default=0) <= 0:
            continue
        positive = [c for c in counts if c > 0]
        consistency = len(positive) / len(counts)
        median_c = float(np.median(positive))
        variance = float(np.std(positive)) if len(positive) > 1 else 0.0
        score = consistency * median_c / (1.0 + variance)
        if score > best_score:
            best_score = score
            best = sep
    if best is not None and best_score >= 0.6:
        return best
    return "whitespace"


def _split_line(line: str, delimiter: str) -> list[str]:
    if delimiter == "whitespace":
        return line.strip().split()
    if delimiter in (",", ";", "|", "\t"):
        try:
            row = next(csv.reader([line], delimiter=delimiter))
            return [c.strip() for c in row]
        except Exception:
            return [c.strip() for c in line.split(delimiter)]
    return [c.strip() for c in line.split(delimiter)]


def _dedupe_columns(raw_names: list[str], width: int) -> list[str]:
    cols: list[str] = []
    seen: dict[str, int] = {}
    for idx in range(width):
        base = str(raw_names[idx]).strip() if idx < len(raw_names) else ""
        if not base or base.lower() == "nan":
            base = f"Col_{idx + 1}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        cols.append(base if count == 0 else f"{base}_{count + 1}")
    return cols


def _detect_forward_or_hash_log(lines: list[str]) -> dict[str, Any] | None:
    """Detect Chinese Forward/CIFLog text logs (STDEP/CURVENAME + #) or #-prefixed header logs (#DEPTH DT GR)."""
    scan = lines[:60]
    kv_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
    kv_meta: dict[str, str] = {}
    curve_names: list[str] = []
    header_end_idx = -1

    for idx, ln in enumerate(scan):
        s = ln.strip()
        if not s:
            continue
        if s == "#" or (s.startswith("#") and set(s.replace(" ", "")) <= {"#", "-", "="}):
            if kv_meta and curve_names:
                header_end_idx = idx + 1
                break
            continue
        m = kv_re.match(ln)
        if m:
            k = m.group(1).strip().upper()
            v = m.group(2).strip()
            kv_meta[k] = v
            if k in ("CURVENAME", "CURVENAMES", "CURVE", "CURVES"):
                parts = [p.strip() for p in re.split(r"[,，;\s]+", v) if p.strip()]
                if parts:
                    curve_names = parts
            continue
        # Stop scanning kv headers once we hit a numeric data line
        toks = s.split()
        if toks:
            try:
                float(toks[0])
                if kv_meta and curve_names:
                    header_end_idx = idx
                break
            except ValueError:
                pass
        if kv_meta and not m:
            break

    if curve_names and header_end_idx >= 0:
        rlev = None
        for rk in ("RLEV", "STEP", "DEPSTEP"):
            if rk in kv_meta:
                try:
                    v = float(kv_meta[rk])
                    if np.isfinite(v) and v > 0:
                        rlev = v
                        break
                except ValueError:
                    pass
        well_name = ""
        for wk in ("WELL", "WELLNAME", "WELL_NAME", "NAME"):
            if kv_meta.get(wk):
                well_name = kv_meta[wk].strip()
                break
        return {
            "kind": "forward_kv",
            "curve_names": curve_names,
            "data_start_idx": header_end_idx,
            "rlev": rlev,
            "well_name": well_name,
        }

    # Format 2: #-prefixed column header line, e.g. "#DEPTH  DT  GR" or "#Depth,AC,DEN"
    for idx, ln in enumerate(scan):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("#").strip()
            if not body:
                continue
            delim = _detect_delimiter([body, *scan[idx + 1 : idx + 15]])
            toks = _split_line(body, delim)
            if len(toks) >= 2:
                # Confirm a following non-empty line looks like data (starts with number or has matching columns)
                for nxt in scan[idx + 1 : idx + 10]:
                    ns = nxt.strip()
                    if not ns or ns.startswith("#"):
                        continue
                    ntoks = _split_line(ns, delim)
                    try:
                        float(ntoks[0])
                        is_num = True
                    except (ValueError, IndexError):
                        is_num = False
                    if is_num or len(ntoks) == len(toks):
                        return {
                            "kind": "hash_header",
                            "curve_names": toks,
                            "data_start_idx": idx + 1,
                            "delimiter": delim,
                            "rlev": None,
                            "well_name": "",
                        }
                    break
        else:
            break
    return None


def resample_well_dataframe(
    df: pd.DataFrame,
    depth_col: str,
    step: float,
    *,
    well_col: str = "",
    max_gap_multiplier: float = 10.0,
) -> pd.DataFrame:
    """Linearly resample numeric columns onto a uniform depth grid without extrapolating across gaps."""
    step_val = float(step)
    if not np.isfinite(step_val) or step_val <= 0:
        raise ValueError("重采样步长必须大于 0。")
    if df.empty or depth_col not in df.columns:
        return df.copy()

    def _resample_one(sub: pd.DataFrame, well_val: str | None = None) -> pd.DataFrame:
        z_raw = pd.to_numeric(sub[depth_col], errors="coerce").to_numpy(dtype=float)
        valid_z = np.isfinite(z_raw) & (z_raw >= 0.0)
        if valid_z.sum() < 2:
            return sub.copy()
        work = sub.loc[valid_z].copy()
        z = z_raw[valid_z]
        order = np.argsort(z, kind="stable")
        z = z[order]
        work = work.iloc[order].reset_index(drop=True)
        # Deduplicate depth keeping first
        _, uniq_idx = np.unique(np.round(z, 6), return_index=True)
        uniq_idx = np.sort(uniq_idx)
        z = z[uniq_idx]
        work = work.iloc[uniq_idx].reset_index(drop=True)
        if len(z) < 2:
            return work

        z_min, z_max = float(z[0]), float(z[-1])
        n_steps = int(np.floor((z_max - z_min) / step_val + 1e-9)) + 1
        if n_steps > 500000:
            raise ValueError(f"重采样点数过多（{n_steps:,} 点），请调大步长。")
        grid = np.round(z_min + np.arange(n_steps, dtype=float) * step_val, 6)
        grid = grid[grid <= z_max + 1e-6]

        out_data: dict[str, Any] = {}
        max_gap = max(step_val * max_gap_multiplier, 5.0)
        for col in work.columns:
            if col == depth_col:
                out_data[col] = grid
            elif well_col and col == well_col:
                out_data[col] = [well_val if well_val is not None else str(work[col].iloc[0])] * len(grid)
            else:
                vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(vals)
                if ok.sum() < 2:
                    out_data[col] = np.full(len(grid), np.nan, dtype=float)
                    continue
                z_ok = z[ok]
                v_ok = vals[ok]
                interp = np.interp(grid, z_ok, v_ok)
                # Mask outside valid range and across large internal gaps
                inside = (grid >= z_ok[0] - 1e-9) & (grid <= z_ok[-1] + 1e-9)
                pos = np.searchsorted(z_ok, grid, side="right") - 1
                pos_c = np.clip(pos, 0, max(len(z_ok) - 2, 0))
                seg_gap = z_ok[pos_c + 1] - z_ok[pos_c]
                exact_hit = np.isclose(grid, z_ok[pos_c], atol=1e-6) | np.isclose(grid, z_ok[pos_c + 1], atol=1e-6)
                keep = inside & ((seg_gap <= max_gap) | exact_hit)
                interp = np.where(keep, interp, np.nan)
                out_data[col] = interp
        return pd.DataFrame(out_data)

    if well_col and well_col in df.columns:
        parts = []
        for wname, grp in df.groupby(df[well_col].astype("string").str.strip(), sort=False):
            parts.append(_resample_one(grp, str(wname)))
        return pd.concat(parts, ignore_index=True) if parts else df.copy()
    return _resample_one(df)


def convert_log_file_to_las(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    import_options: dict[str, Any] | None = None,
    depth_col: str = "",
    depth_unit: str = "m",
    well_col: str = "",
    well_name_override: str = "",
    null_value: str = "-999.25",
    resample_step: float | None = None,
) -> list[Path]:
    """Convert any supported well log file (Forward/CIFLog, #header, CSV/TXT/Excel/LAS) into standard LAS 2.0."""
    from .well_export import _write_las_file, sanitize_filename
    from .config import unit_factor

    src = Path(source_path).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    df, meta = read_universal_table(src, import_options)
    if df.empty:
        raise ValueError(f"{src.name}：未解析出有效数据行。")

    headers = [str(c) for c in df.columns]
    units_map = dict(meta.get("units") or {})

    # Auto-detect depth & well column if not explicitly supplied
    d_col = depth_col if depth_col in headers else ""
    w_col = well_col if well_col in headers else ""
    if not w_col:
        for h in headers:
            if h.strip().lower() in ("well", "井", "井名", "井号", "wellname"):
                w_col = h
                break
    if not d_col:
        for pref in ("depth", "md", "dept", "深度", "井深", "测深", "tvd"):
            hit = next((h for h in headers if h != w_col and h.strip().lower() == pref), None)
            if hit:
                d_col = hit
                break
    if not d_col:
        d_col = next((h for h in headers if h != w_col), headers[0])

    # Split per well if multi-well file
    groups: list[tuple[str, pd.DataFrame]] = []
    if w_col and w_col in df.columns:
        for wn, grp in df.groupby(df[w_col].astype("string").str.strip(), sort=False):
            w_str = str(wn).strip() or well_name_override or meta.get("well_name") or src.stem
            groups.append((w_str, grp.drop(columns=[w_col]).copy()))
    else:
        w_str = well_name_override or str(meta.get("well_name") or "").strip() or src.stem
        groups.append((w_str, df.copy()))

    written: list[Path] = []
    used_stems: set[str] = set()
    for w_str, grp in groups:
        z_m = pd.to_numeric(grp[d_col], errors="coerce").to_numpy(dtype=float) * unit_factor("Depth", depth_unit)
        valid_z = np.isfinite(z_m) & (z_m >= 0.0)
        grp = grp.loc[valid_z].copy()
        if grp.empty:
            continue
        grp["Depth"] = z_m[valid_z]
        curve_cols = [c for c in grp.columns if c not in (d_col, "Depth")]
        keep_cols = ["Depth"] + [c for c in curve_cols if pd.to_numeric(grp[c], errors="coerce").notna().any()]
        out_df = grp[keep_cols].copy()
        for c in keep_cols[1:]:
            out_df[c] = pd.to_numeric(out_df[c], errors="coerce")
        out_df = out_df.sort_values("Depth", kind="stable").reset_index(drop=True)
        if resample_step is not None and float(resample_step) > 0:
            out_df = resample_well_dataframe(out_df, "Depth", float(resample_step))

        stem = sanitize_filename(w_str if len(groups) > 1 or well_name_override else src.stem)
        cand = stem
        k = 2
        while cand.casefold() in used_stems:
            cand = f"{stem}_{k}"
            k += 1
        used_stems.add(cand.casefold())
        las_path = out_root / f"{cand}.las"
        if las_path.resolve() == src:
            las_path = out_root / f"{cand}_converted.las"
        _write_las_file(las_path, w_str, out_df, units_map, null_value=null_value or "-999.25")
        written.append(las_path)
    if not written:
        raise ValueError(f"{src.name}：过滤非法深度后无有效测井数据可转换。")
    return written


def parse_las_file(
    path: str | Path,
    *,
    encoding: str = "auto",
    nrows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse standard LAS 2.0 well log file into (DataFrame, metadata)."""
    p = Path(path)
    lines, used_enc = _read_text_lines(p, encoding=encoding)
    section = ""
    well_meta: dict[str, str] = {}
    curve_names: list[str] = []
    curve_units: dict[str, str] = {}
    null_val: float | None = -999.25
    wrap = False
    ascii_tokens: list[str] = []
    data_rows: list[list[str]] = []

    line_re = re.compile(r"^\s*([^\s.:]+)\s*\.([^\s:]*)(?:\s+(.*?))?\s*(?::(.*))?$")

    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("~"):
            tag = s[1:2].upper()
            if tag == "V":
                section = "V"
            elif tag == "W":
                section = "W"
            elif tag == "C":
                section = "C"
            elif tag == "A":
                section = "A"
                # Handle optional header on ~A line itself (unlikely to have data)
            else:
                section = "O"
            continue

        if section == "V":
            m = line_re.match(ln)
            if m and m.group(1).upper() == "WRAP":
                wrap = (m.group(3) or "").strip().upper().startswith("Y")
        elif section == "W":
            m = line_re.match(ln)
            if m:
                mnem = m.group(1).strip().upper()
                val = (m.group(3) or "").strip()
                well_meta[mnem] = val
                if mnem == "NULL":
                    try:
                        null_val = float(val)
                    except ValueError:
                        pass
        elif section == "C":
            m = line_re.match(ln)
            if m:
                mnem = m.group(1).strip()
                unit = (m.group(2) or "").strip()
                if mnem:
                    curve_names.append(mnem)
                    if unit:
                        curve_units[mnem] = unit
        elif section == "A":
            tokens = s.split()
            if not tokens:
                continue
            if wrap or (curve_names and len(tokens) != len(curve_names)):
                ascii_tokens.extend(tokens)
                if curve_names:
                    ncols = len(curve_names)
                    while len(ascii_tokens) >= ncols:
                        data_rows.append(ascii_tokens[:ncols])
                        del ascii_tokens[:ncols]
                        if nrows is not None and len(data_rows) >= nrows:
                            break
            else:
                data_rows.append(tokens)
            if nrows is not None and len(data_rows) >= nrows:
                break

    if not curve_names:
        raise ValueError(f"{p.name}：未在 LAS 文件中找到 ~Curve 曲线定义段")
    cols = _dedupe_columns(curve_names, len(curve_names))
    if not data_rows:
        df = pd.DataFrame(columns=cols)
    else:
        arr = []
        for row in data_rows:
            if len(row) < len(cols):
                row = row + [""] * (len(cols) - len(row))
            arr.append(row[: len(cols)])
        df = pd.DataFrame(arr, columns=cols)
        for col in cols:
            num = pd.to_numeric(df[col], errors="coerce")
            if null_val is not None and np.isfinite(null_val):
                num = num.mask(np.isclose(num.to_numpy(dtype=float, na_value=np.nan), null_val, rtol=1e-6, atol=1e-6))
            df[col] = num

    # Remap units dict in case of deduped names
    mapped_units = {}
    for orig, col in zip(curve_names, cols):
        if orig in curve_units:
            mapped_units[col] = curve_units[orig]

    well_name = well_meta.get("WELL", "").strip()
    return df, {
        "units": mapped_units,
        "well_name": well_name,
        "null_value": null_val,
        "encoding": used_enc,
        "sheets": [],
        "format": "las",
    }


def preview_raw_file(
    path: str | Path,
    *,
    encoding: str = "auto",
    sheet_name: str = "",
    max_rows: int = 40,
) -> tuple[list[tuple[int, str]], list[str]]:
    """Return ([(1-based row number, preview text), ...], sheet_names) for raw file inspection."""
    p = Path(path)
    if is_excel_file(p):
        sheets = list_excel_sheets(p)
        target_sheet = sheet_name if sheet_name in sheets else (sheets[0] if sheets else 0)
        raw = pd.read_excel(
            p,
            sheet_name=target_sheet,
            header=None,
            nrows=max_rows,
            dtype=object,
            engine="openpyxl" if p.suffix.lower() == ".xlsx" else None,
        )
        rows = []
        for i in range(len(raw)):
            vals = ["" if pd.isna(v) else str(v).strip() for v in raw.iloc[i].tolist()]
            rows.append((i + 1, " | ".join(vals)))
        return rows, sheets
    lines, _ = _read_text_lines(p, encoding=encoding, max_lines=max_rows)
    return [(i + 1, line) for i, line in enumerate(lines)], []


def _apply_null_sentinels(df: pd.DataFrame, sentinels: list[float], protected_cols: set[str]) -> pd.DataFrame:
    if not sentinels or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if col in protected_cols:
            continue
        num = pd.to_numeric(out[col], errors="coerce")
        valid_num = num.notna()
        if not valid_num.any():
            continue
        arr = num.to_numpy(dtype=float, na_value=np.nan)
        mask = np.zeros(len(arr), dtype=bool)
        for sentinel in sentinels:
            mask |= np.isclose(arr, sentinel, rtol=1e-6, atol=1e-6)
        if mask.any():
            # Only replace matched numeric cells, keeping original non-null text if mixed
            if pd.api.types.is_numeric_dtype(out[col]):
                out.loc[mask, col] = np.nan
            else:
                out[col] = num.mask(mask)
    return out


def read_universal_table(
    path: str | Path,
    options: dict[str, Any] | None = None,
    *,
    dtype: dict[str, Any] | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read Excel, CSV, TXT, or LAS 2.0 using universal options and return (DataFrame, metadata)."""
    p = Path(path)
    opts = dict(DEFAULT_UNIVERSAL_OPTIONS)
    if options:
        opts.update({k: v for k, v in options.items() if v is not None})

    if is_las_file(p):
        df, meta = parse_las_file(p, encoding=str(opts.get("encoding", "auto")), nrows=nrows)
        sentinels = _parse_null_sentinels(opts.get("null_values", ""))
        protected = set(dtype.keys()) if isinstance(dtype, dict) else set()
        if sentinels:
            df = _apply_null_sentinels(df, sentinels, protected)
        return df, meta

    header_row = max(0, int(opts.get("header_row", 1)))
    unit_row = max(0, int(opts.get("unit_row", 0)))
    data_row = max(1, int(opts.get("data_row", max(header_row + 1, unit_row + 1, 1))))
    if header_row > 0 and data_row <= header_row:
        data_row = header_row + 1
    if unit_row > 0 and data_row <= unit_row:
        data_row = unit_row + 1

    sentinels = _parse_null_sentinels(opts.get("null_values", ""))
    protected = set(dtype.keys()) if isinstance(dtype, dict) else set()

    if is_excel_file(p):
        sheets = list_excel_sheets(p)
        sheet_name = str(opts.get("sheet_name", "") or "")
        target_sheet: str | int = sheet_name if sheet_name in sheets else (sheets[0] if sheets else 0)
        max_read = (data_row - 1 + nrows) if nrows is not None else None
        raw = pd.read_excel(
            p,
            sheet_name=target_sheet,
            header=None,
            nrows=max_read,
            dtype=object,
            engine="openpyxl" if p.suffix.lower() == ".xlsx" else None,
        )
        if raw.empty:
            return pd.DataFrame(), {"units": {}, "well_name": "", "sheets": sheets, "format": "excel"}
        width = raw.shape[1]
        if header_row > 0 and header_row <= len(raw):
            raw_headers = ["" if pd.isna(v) else str(v).strip() for v in raw.iloc[header_row - 1].tolist()]
        else:
            raw_headers = [f"Col_{i + 1}" for i in range(width)]
        cols = _dedupe_columns(raw_headers, width)

        units_map: dict[str, str] = {}
        if unit_row > 0 and unit_row <= len(raw):
            raw_units = ["" if pd.isna(v) else str(v).strip() for v in raw.iloc[unit_row - 1].tolist()]
            for col, u in zip(cols, raw_units):
                if u:
                    units_map[col] = u

        data_df = raw.iloc[data_row - 1 :].copy()
        data_df.columns = cols
        data_df = data_df.dropna(how="all").reset_index(drop=True)
        if nrows is not None:
            data_df = data_df.iloc[:nrows].copy()
        for col in cols:
            if col in protected:
                data_df[col] = data_df[col].astype("string")
            else:
                converted = pd.to_numeric(data_df[col], errors="coerce")
                # Keep numeric conversion only if most non-null cells are numeric
                non_null = data_df[col].notna().sum()
                if non_null > 0 and converted.notna().sum() >= max(1, int(non_null * 0.5)):
                    data_df[col] = converted
        data_df = _apply_null_sentinels(data_df, sentinels, protected)
        return data_df, {
            "units": units_map,
            "well_name": "",
            "sheets": sheets,
            "sheet_name": target_sheet if isinstance(target_sheet, str) else (sheets[0] if sheets else ""),
            "format": "excel",
        }

    # Delimited text (.csv / .txt / .dat / .asc)
    max_lines = (data_row - 1 + nrows + 40) if nrows is not None else None
    lines, used_enc = _read_text_lines(p, encoding=str(opts.get("encoding", "auto")), max_lines=max_lines)
    if not lines:
        return pd.DataFrame(), {"units": {}, "well_name": "", "encoding": used_enc, "sheets": [], "format": "text"}

    # Auto-detect Forward/CIFLog (STDEP/CURVENAME + #) or #-prefixed header (#DEPTH DT GR) when using default row settings
    is_default_rows = (header_row == 1 and unit_row == 0 and data_row == 2)
    detected_log = _detect_forward_or_hash_log(lines) if is_default_rows else None
    if detected_log is not None:
        start_idx = int(detected_log["data_start_idx"])
        delim = str(opts.get("delimiter", "auto") or "auto")
        if delim == "auto":
            delim = detected_log.get("delimiter") or _detect_delimiter(lines[start_idx : start_idx + 20])
        header_tokens = list(detected_log["curve_names"])
        parsed_rows: list[list[str]] = []
        for ln in lines[start_idx:]:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parsed_rows.append(_split_line(ln, delim))
            if nrows is not None and len(parsed_rows) >= nrows:
                break
        width = max(len(header_tokens), max((len(r) for r in parsed_rows), default=0))
        if width == 0:
            return pd.DataFrame(), {"units": {}, "well_name": detected_log.get("well_name", ""), "encoding": used_enc, "delimiter": delim, "sheets": [], "format": detected_log["kind"]}
        cols = _dedupe_columns(header_tokens, width)
        padded = [r[:width] + [""] * max(0, width - len(r)) for r in parsed_rows]
        data_df = pd.DataFrame(padded, columns=cols)
        data_df = data_df.map(lambda x: np.nan if isinstance(x, str) and not x.strip() else x).dropna(how="all").reset_index(drop=True)
        for col in cols:
            if col in protected:
                data_df[col] = data_df[col].astype("string")
            else:
                converted = pd.to_numeric(data_df[col], errors="coerce")
                non_null = data_df[col].notna().sum()
                if non_null > 0 and converted.notna().sum() >= max(1, int(non_null * 0.5)):
                    data_df[col] = converted
        data_df = _apply_null_sentinels(data_df, sentinels, protected)
        return data_df, {
            "units": {},
            "well_name": str(detected_log.get("well_name") or ""),
            "rlev": detected_log.get("rlev"),
            "encoding": used_enc,
            "delimiter": delim,
            "sheets": [],
            "format": detected_log["kind"],
            "data_start_row": start_idx + 1,
        }

    delim = str(opts.get("delimiter", "auto") or "auto")
    if delim == "auto":
        sample_start = max(0, min(header_row - 1 if header_row > 0 else data_row - 1, len(lines) - 1))
        delim = _detect_delimiter(lines[sample_start : sample_start + 20])

    header_tokens = _split_line(lines[header_row - 1], delim) if (header_row > 0 and header_row <= len(lines)) else []
    unit_tokens = _split_line(lines[unit_row - 1], delim) if (unit_row > 0 and unit_row <= len(lines)) else []

    parsed_rows: list[list[str]] = []
    for ln in lines[data_row - 1 :]:
        if not ln.strip():
            continue
        parsed_rows.append(_split_line(ln, delim))
        if nrows is not None and len(parsed_rows) >= nrows:
            break

    width = max(
        len(header_tokens),
        max((len(r) for r in parsed_rows), default=0),
    )
    if width == 0:
        return pd.DataFrame(), {"units": {}, "well_name": "", "encoding": used_enc, "delimiter": delim, "sheets": [], "format": "text"}

    cols = _dedupe_columns(header_tokens if header_row > 0 else [], width)
    units_map = {}
    if unit_tokens:
        for col, u in zip(cols, unit_tokens):
            if u:
                units_map[col] = u

    padded = [r[:width] + [""] * max(0, width - len(r)) for r in parsed_rows]
    data_df = pd.DataFrame(padded, columns=cols)
    data_df = data_df.map(lambda x: np.nan if isinstance(x, str) and not x.strip() else x).dropna(how="all").reset_index(drop=True)

    for col in cols:
        if col in protected:
            data_df[col] = data_df[col].astype("string")
        else:
            converted = pd.to_numeric(data_df[col], errors="coerce")
            non_null = data_df[col].notna().sum()
            if non_null > 0 and converted.notna().sum() >= max(1, int(non_null * 0.5)):
                data_df[col] = converted
    data_df = _apply_null_sentinels(data_df, sentinels, protected)
    return data_df, {
        "units": units_map,
        "well_name": "",
        "encoding": used_enc,
        "delimiter": delim,
        "sheets": [],
        "format": "text",
    }
