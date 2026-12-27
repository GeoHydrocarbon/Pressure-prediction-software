"""Serialization, multi-well project state, Excel I/O, benchmark preset, execution, and export for 1D Basin Modeling."""
from __future__ import annotations

from copy import deepcopy
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np

from .guo_overpressure import GuoOverpressureParams, PaleoPressurePoint
from .kinetics import KINETIC_PRESETS, build_kinetic_presets, kinetic_presets_to_dict
from .lithology import (
    BASINMOD_LITHOLOGIES,
    FluidRockConstants,
    LITHOLOGY_ORDER,
    build_lithology_library,
    lithology_library_to_dict,
    mix_lithologies,
)
from .plotting import (
    plot_burial_and_maturity,
    plot_overpressure_history,
    plot_present_calibration,
    plot_source_rock_kinetics,
)
from .solver import (
    BasinModelConfig,
    BasinSimulationResult,
    HorizonTrace,
    LayerEvent,
    SourceRockSpec,
    _solve_thermal_step,
    compute_rifting_heat_flow_history,
    run_1d_basin_model,
)


THERMAL_MODEL_CHOICES = (
    ("gradient", "Gradient（地温梯度法）"),
    ("steady_state", "Steady-State Heat Flow（稳态热流法）"),
    ("transient", "Transient Heat Flow（瞬态热流法）"),
    ("rifting", "Rifting Heat Flow（裂谷拉张热流法）"),
)


def default_options() -> dict[str, Any]:
    return {
        "thermal_model": "transient",
        "surface_temp_c": 15.0,
        "gradient_c_per_100m": 3.0,
        "thermal_mixing": "geometric",
        "apply_sekiguchi_temp_corr": True,
        "apply_water_k_temp_corr": True,
        "compare_without_sekiguchi": True,
        "include_radiogenic_heat": False,
        "couple_compaction_overpressure": True,
        "include_hc_overpressure": True,
        "enable_oil_cracking": True,
        "fracture_grad_ratio": 0.85,
        "salinity_frac": 0.035,
        "max_dt_ma": 0.20,
        "target_sublayer_m": 35.0,
        "min_sublayers_per_fm": 4,
        "calibrate_present_thickness": True,
        "thickness_calib_tol_m": 0.15,
        "thickness_calib_max_iter": 5,
        "thermal_picard_iters": 3,
        "overpressure_target_formations": ["Es3", "Es4scs", "Es4scx"],
        "guo_overpressure": GuoOverpressureParams().to_dict(),
    }


def default_rifting_episodes() -> list[dict[str, float]]:
    return [
        {
            "rift_start_ma": 50.0,
            "rift_end_ma": 32.0,
            "beta": 1.35,
            "present_hf_mw_m2": 42.15,
            "base_hf_mw_m2": 42.15,
            "litho_thickness_km": 125.0,
        }
    ]


def default_global_defaults() -> dict[str, Any]:
    """Return standard BasinMod-aligned global default parameters."""
    return {
        "lithology_library": lithology_library_to_dict(BASINMOD_LITHOLOGIES),
        "fluid_constants": FluidRockConstants().to_dict(),
        "kinetic_presets": kinetic_presets_to_dict(KINETIC_PRESETS),
        "options": default_options(),
    }


def normalize_global_defaults(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = default_global_defaults()
    if not isinstance(raw, dict):
        return base
    if isinstance(raw.get("lithology_library"), dict):
        base["lithology_library"] = lithology_library_to_dict(build_lithology_library(raw["lithology_library"]))
    if isinstance(raw.get("fluid_constants"), dict):
        base["fluid_constants"] = FluidRockConstants.from_dict(raw["fluid_constants"]).to_dict()
    if isinstance(raw.get("kinetic_presets"), dict):
        base["kinetic_presets"] = kinetic_presets_to_dict(build_kinetic_presets(raw["kinetic_presets"]))
    if isinstance(raw.get("options"), dict):
        base["options"].update(raw["options"])
    base["options"]["guo_overpressure"] = GuoOverpressureParams.from_dict(
        base["options"].get("guo_overpressure")
    ).to_dict()
    return base


def benchmark_test_well_payload(global_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the verified 10-formation benchmark well parameters (no external file dependency)."""
    defaults = normalize_global_defaults(global_defaults)
    return {
        "well_name": "基准测试井",
        "events": [
            {"name": "Qp", "event_type": "F", "begin_age_ma": 2.0, "top_depth_m": 0.0, "present_thick_m": 280.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 37.0, "Shale": 63.0}},
            {"name": "N2mE", "event_type": "E", "begin_age_ma": 4.7, "top_depth_m": None, "present_thick_m": None, "eroded_thick_m": -80.0, "lithology_mix": {}},
            {"name": "N2m", "event_type": "F", "begin_age_ma": 12.0, "top_depth_m": 280.0, "present_thick_m": 774.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 18.84, "Siltstone": 3.931, "Shale": 77.23}},
            {"name": "N1g", "event_type": "F", "begin_age_ma": 16.6, "top_depth_m": 1054.0, "present_thick_m": 418.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 78.97, "Shale": 21.03}},
            {"name": "EdE", "event_type": "E", "begin_age_ma": 24.6, "top_depth_m": None, "present_thick_m": None, "eroded_thick_m": -235.0, "lithology_mix": {}},
            {"name": "Ed", "event_type": "F", "begin_age_ma": 32.6, "top_depth_m": 1472.0, "present_thick_m": 114.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 65.09, "Siltstone": 9.528, "Shale": 25.38}},
            {"name": "Es1", "event_type": "F", "begin_age_ma": 36.0, "top_depth_m": 1586.0, "present_thick_m": 79.0, "eroded_thick_m": None, "lithology_mix": {"Siltstone": 100.0}},
            {"name": "Es2", "event_type": "F", "begin_age_ma": 38.0, "top_depth_m": 1665.0, "present_thick_m": 355.0, "eroded_thick_m": None, "lithology_mix": {"Siltstone": 100.0}},
            {"name": "Es3", "event_type": "F", "begin_age_ma": 41.5, "top_depth_m": 2020.0, "present_thick_m": 974.0, "eroded_thick_m": None, "lithology_mix": {"Siltstone": 8.0, "Shale": 86.0, "Limestone": 6.0}},
            {"name": "Es4scs", "event_type": "F", "begin_age_ma": 43.5, "top_depth_m": 2994.0, "present_thick_m": 392.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 31.5, "Siltstone": 2.9, "Shale": 25.4, "Limestone": 35.4, "Dolomite": 4.8}},
            {"name": "Es4scx", "event_type": "F", "begin_age_ma": 47.0, "top_depth_m": 3386.0, "present_thick_m": 84.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 33.1, "Siltstone": 2.8, "Shale": 30.4, "Limestone": 28.3, "Dolomite": 5.4}},
            {"name": "Es4x", "event_type": "F", "begin_age_ma": 50.5, "top_depth_m": 3470.0, "present_thick_m": 180.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 28.1, "Siltstone": 2.8, "Shale": 25.4, "Limestone": 18.3, "Dolomite": 5.4, "Evaporite": 20.0}},
        ],
        "source_rocks": [
            {
                "formation": "Es4scs",
                "kinetic_name": "Type II (Burnham '89)",
                "toc_wt_pct": 2.8,
                "hi_mg_g": 550.0,
                "expulsion_sat_threshold": 0.10,
            }
        ],
        "heat_flow_history": [
            {"age_ma": 0.0, "heat_flow_mw_m2": 42.15},
            {"age_ma": 5.0, "heat_flow_mw_m2": 43.42},
            {"age_ma": 10.0, "heat_flow_mw_m2": 44.7872},
            {"age_ma": 15.0, "heat_flow_mw_m2": 46.2508},
            {"age_ma": 20.0, "heat_flow_mw_m2": 47.7998},
            {"age_ma": 25.0, "heat_flow_mw_m2": 49.4032},
            {"age_ma": 30.0, "heat_flow_mw_m2": 50.9872},
            {"age_ma": 35.0, "heat_flow_mw_m2": 52.3975},
            {"age_ma": 40.0, "heat_flow_mw_m2": 53.3611},
            {"age_ma": 45.0, "heat_flow_mw_m2": 53.6529},
            {"age_ma": 50.0, "heat_flow_mw_m2": 53.2309},
            {"age_ma": 65.0, "heat_flow_mw_m2": 26.8288},
        ],
        "observed_ro": [
            {"tvd_m": 3369.440994, "ro": 0.62},
            {"tvd_m": 3381.92143, "ro": 0.63},
            {"tvd_m": 3391.82418, "ro": 0.67},
            {"tvd_m": 3402.360509, "ro": 0.68},
            {"tvd_m": 3406.422475, "ro": 0.68},
            {"tvd_m": 3411.05798, "ro": 0.70},
            {"tvd_m": 3415.603541, "ro": 0.69},
            {"tvd_m": 3423.504199, "ro": 0.72},
            {"tvd_m": 3431.179489, "ro": 0.73},
        ],
        "observed_bht": [],
        "paleo_pressure_points": [],
        "options": deepcopy(defaults["options"]),
        "lithology_library": deepcopy(defaults["lithology_library"]),
        "fluid_constants": deepcopy(defaults["fluid_constants"]),
        "kinetic_presets": deepcopy(defaults["kinetic_presets"]),
    }


def blank_well_payload(well_name: str, global_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a starter 1D basin modeling payload for a new well inheriting global defaults."""
    defaults = normalize_global_defaults(global_defaults)
    opts = deepcopy(defaults["options"])
    opts["overpressure_target_formations"] = ["Layer2", "Layer3"]
    return {
        "well_name": well_name.strip() or "新盆模井",
        "events": [
            {"name": "Layer1", "event_type": "F", "begin_age_ma": 10.0, "top_depth_m": 0.0, "present_thick_m": 800.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 50.0, "Shale": 50.0}},
            {"name": "Layer2", "event_type": "F", "begin_age_ma": 30.0, "top_depth_m": 800.0, "present_thick_m": 1200.0, "eroded_thick_m": None, "lithology_mix": {"Siltstone": 20.0, "Shale": 80.0}},
            {"name": "Layer3", "event_type": "F", "begin_age_ma": 50.0, "top_depth_m": 2000.0, "present_thick_m": 1000.0, "eroded_thick_m": None, "lithology_mix": {"Sandstone": 30.0, "Shale": 40.0, "Limestone": 30.0}},
        ],
        "source_rocks": [
            {"formation": "Layer3", "kinetic_name": "Type II (Burnham '89)", "toc_wt_pct": 2.5, "hi_mg_g": 550.0, "expulsion_sat_threshold": 0.10},
        ],
        "heat_flow_history": [
            {"age_ma": 0.0, "heat_flow_mw_m2": 50.0},
            {"age_ma": 25.0, "heat_flow_mw_m2": 55.0},
            {"age_ma": 50.0, "heat_flow_mw_m2": 60.0},
        ],
        "observed_ro": [],
        "observed_bht": [],
        "paleo_pressure_points": [],
        "options": opts,
        "lithology_library": deepcopy(defaults["lithology_library"]),
        "fluid_constants": deepcopy(defaults["fluid_constants"]),
        "kinetic_presets": deepcopy(defaults["kinetic_presets"]),
    }


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return float(value)


def load_basin_excel(xlsx_path: str | Path, existing_lithology_map: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    """Import stratigraphy ('沉积顶底深度' or first sheet) and measured Ro ('Ro') from an Excel workbook."""
    import openpyxl

    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"未找到 Excel 文件：{path}")

    wb = openpyxl.load_workbook(path, data_only=True)
    warnings: list[str] = []

    strat_sheet_name = "沉积顶底深度" if "沉积顶底深度" in wb.sheetnames else wb.sheetnames[0]
    ws_strat = wb[strat_sheet_name]
    rows = list(ws_strat.iter_rows(values_only=True))
    if len(rows) < 2:
        raise ValueError(f"工作表 '{strat_sheet_name}' 数据行数不足。")

    header = [str(c).strip().lower() if c is not None else "" for c in rows[0]]

    def find_col(candidates: tuple[str, ...], fallback: int) -> int:
        for idx, text in enumerate(header):
            for cand in candidates:
                if cand in text:
                    return idx
        return fallback

    c_name = find_col(("formation", "层名", "地层"), 1)
    c_type = find_col(("type", "类型"), 2)
    c_age = find_col(("begin age", "age", "起始年龄", "年龄"), 3)
    c_top = find_col(("top depth", "top", "顶深"), 4)
    c_thick = find_col(("present thick", "thick", "现今厚度", "厚度"), 5)
    c_erod = find_col(("eroded thick", "erod", "剥蚀"), 6)

    lith_lookup = existing_lithology_map or {}
    events: list[dict[str, Any]] = []
    for row in rows[1:]:
        if len(row) <= max(c_name, c_type, c_age):
            continue
        raw_name = row[c_name]
        if raw_name is None or not str(raw_name).strip():
            continue
        name = str(raw_name).strip()
        ev_type = str(row[c_type]).strip().upper() if row[c_type] is not None else "F"
        if ev_type not in ("F", "E"):
            raise ValueError(f"地层 '{name}' 的事件类型 '{ev_type}' 无效，应为 F 或 E。")
        begin_age = _to_float_or_none(row[c_age])
        if begin_age is None:
            raise ValueError(f"地层 '{name}' 缺少起始年龄 Begin age。")
        top_depth = _to_float_or_none(row[c_top]) if c_top < len(row) else None
        present_thick = _to_float_or_none(row[c_thick]) if c_thick < len(row) else None
        eroded_thick = _to_float_or_none(row[c_erod]) if c_erod < len(row) else None

        mix: dict[str, float] = {}
        if ev_type == "F":
            if name in lith_lookup and lith_lookup[name]:
                mix = deepcopy(lith_lookup[name])
            else:
                mix = {"Shale": 100.0}
                warnings.append(f"层位 '{name}' 未匹配到岩性配比，暂设为 100% Shale，请在岩性表中核对。")

        events.append({
            "name": name,
            "event_type": ev_type,
            "begin_age_ma": begin_age,
            "top_depth_m": top_depth,
            "present_thick_m": present_thick,
            "eroded_thick_m": eroded_thick,
            "lithology_mix": mix,
        })

    if not events:
        raise ValueError(f"工作表 '{strat_sheet_name}' 未解析到有效层位事件。")

    observed_ro: list[dict[str, float]] = []
    ro_sheet_name = next((s for s in wb.sheetnames if s.strip().lower() == "ro"), None)
    if ro_sheet_name is not None:
        ws_ro = wb[ro_sheet_name]
        ro_rows = list(ws_ro.iter_rows(values_only=True))
        if len(ro_rows) >= 2:
            ro_header = [str(c).strip().lower() if c is not None else "" for c in ro_rows[0]]
            tvd_idx = next((i for i, h in enumerate(ro_header) if "tvd" in h or "垂深" in h), None)
            if tvd_idx is not None:
                ro_idx = next((i for i in range(tvd_idx + 1, len(ro_header)) if "ro" in ro_header[i]), None)
                if ro_idx is None:
                    ro_idx = next((i for i, h in enumerate(ro_header) if "ro" in h), tvd_idx + 1)
                depth_idx = tvd_idx
            else:
                depth_idx = next((i for i, h in enumerate(ro_header) if any(k in h for k in ("depth", "md", "深度"))), 0)
                ro_idx = next((i for i, h in enumerate(ro_header) if "ro" in h), 1)
                warnings.append("Ro 工作表未找到 TVD 列，已使用深度列代替。")

            for row in ro_rows[1:]:
                if len(row) <= max(depth_idx, ro_idx):
                    continue
                z_val = _to_float_or_none(row[depth_idx])
                r_val = _to_float_or_none(row[ro_idx])
                if z_val is not None and r_val is not None and r_val > 0:
                    observed_ro.append({"tvd_m": z_val, "ro": r_val})

    observed_bht: list[dict[str, float]] = []
    bht_sheet_name = next((s for s in wb.sheetnames if any(k in s.strip().lower() for k in ("bht", "temp", "地温", "温度"))), None)
    if bht_sheet_name is not None:
        ws_bht = wb[bht_sheet_name]
        bht_rows = list(ws_bht.iter_rows(values_only=True))
        if len(bht_rows) >= 2:
            bht_header = [str(c).strip().lower() if c is not None else "" for c in bht_rows[0]]
            z_idx = next((i for i, h in enumerate(bht_header) if any(k in h for k in ("tvd", "depth", "垂深", "深度"))), 0)
            t_idx = next((i for i, h in enumerate(bht_header) if any(k in h for k in ("bht", "temp", "温度", "地温"))), 1)
            for row in bht_rows[1:]:
                if len(row) <= max(z_idx, t_idx):
                    continue
                z_val = _to_float_or_none(row[z_idx])
                t_val = _to_float_or_none(row[t_idx])
                if z_val is not None and t_val is not None:
                    observed_bht.append({"tvd_m": z_val, "temp_c": t_val})

    return {
        "events": events,
        "observed_ro": observed_ro,
        "observed_bht": observed_bht,
        "warnings": warnings,
        "strat_sheet": strat_sheet_name,
        "ro_sheet": ro_sheet_name,
        "bht_sheet": bht_sheet_name,
    }


def export_blank_excel_template(target_path: str | Path) -> Path:
    """Export a clean BasinMod-compatible Excel input template ('沉积顶底深度' + 'Ro' + 'BHT')."""
    import openpyxl

    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "沉积顶底深度"
    ws.append(["备注", "Formation", "Type", "Begin age", "Top Depth", "Present thick", "eroded thick"])
    ws.append(["自上而下(最新->最老)", "Qp", "F", 2.0, 0.0, 280.0, None])
    ws.append(["剥蚀事件示例", "N2mE", "E", 4.7, None, None, -80.0])
    ws.append(["", "N2m", "F", 12.0, 280.0, 774.0, None])

    ws_ro = wb.create_sheet("Ro")
    ws_ro.append(["MD", "Ro", "TVD", "Ro"])
    ws_ro.append([3500.0, 0.65, 3380.0, 0.65])

    ws_bht = wb.create_sheet("BHT")
    ws_bht.append(["TVD (m)", "BHT (°C)"])
    ws_bht.append([2500.0, 92.0])
    ws_bht.append([3500.0, 120.0])
    wb.save(path)
    return path


def normalize_payload(payload: dict[str, Any] | None, global_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Ensure a single-well basin_modeling config dict has complete defaults."""
    defaults = normalize_global_defaults(global_defaults)
    if not isinstance(payload, dict) or not payload.get("events"):
        return benchmark_test_well_payload(defaults)
    opts = deepcopy(defaults["options"])
    if isinstance(payload.get("options"), dict):
        opts.update(payload["options"])
    lith_lib = (
        lithology_library_to_dict(build_lithology_library(payload["lithology_library"]))
        if isinstance(payload.get("lithology_library"), dict)
        else deepcopy(defaults["lithology_library"])
    )
    fluid_consts = (
        FluidRockConstants.from_dict(payload["fluid_constants"]).to_dict()
        if isinstance(payload.get("fluid_constants"), dict)
        else deepcopy(defaults["fluid_constants"])
    )
    kin_presets = (
        kinetic_presets_to_dict(build_kinetic_presets(payload["kinetic_presets"]))
        if isinstance(payload.get("kinetic_presets"), dict)
        else deepcopy(defaults["kinetic_presets"])
    )
    paleo_pts: list[dict[str, Any]] = []
    for raw_pt in payload.get("paleo_pressure_points") or []:
        if isinstance(raw_pt, Mapping) if False else isinstance(raw_pt, dict):
            try:
                paleo_pts.append(PaleoPressurePoint.from_dict(raw_pt).to_dict())
            except Exception:
                continue
    return {
        "well_name": str(payload.get("well_name") or "未命名井").strip() or "未命名井",
        "events": deepcopy(payload.get("events", [])),
        "source_rocks": deepcopy(payload.get("source_rocks", [])),
        "heat_flow_history": deepcopy(payload.get("heat_flow_history", [])),
        "observed_ro": deepcopy(payload.get("observed_ro", [])),
        "observed_bht": deepcopy(payload.get("observed_bht", [])),
        "paleo_pressure_points": paleo_pts,
        "surface_temp_history": deepcopy(payload.get("surface_temp_history", [])),
        "gradient_history": deepcopy(payload.get("gradient_history", [])),
        "rifting_episodes": deepcopy(payload.get("rifting_episodes") or default_rifting_episodes()),
        "custom_lithologies": deepcopy(payload.get("custom_lithologies", {})),
        "options": opts,
        "lithology_library": lith_lib,
        "fluid_constants": fluid_consts,
        "kinetic_presets": kin_presets,
    }


def normalize_project_state(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize project-level `basin_modeling:` section supporting multi-well + global defaults + v1 migration."""
    if not isinstance(raw, dict) or not raw:
        defaults = default_global_defaults()
        return {
            "active_well": "",
            "global_defaults": defaults,
            "wells": {},
        }
    # Migrate v1 single-well payload automatically
    if "events" in raw and "wells" not in raw:
        defaults = default_global_defaults()
        well = normalize_payload(raw, defaults)
        wname = well["well_name"]
        return {
            "active_well": wname,
            "global_defaults": defaults,
            "wells": {wname: well},
        }
    defaults = normalize_global_defaults(raw.get("global_defaults"))
    wells_out: dict[str, dict[str, Any]] = {}
    raw_wells = raw.get("wells")
    if isinstance(raw_wells, dict):
        for name, item in raw_wells.items():
            if not isinstance(item, dict):
                continue
            w = normalize_payload(dict(item, well_name=str(item.get("well_name") or name)), defaults)
            wells_out[w["well_name"]] = w
    active = str(raw.get("active_well") or "").strip()
    if active and active not in wells_out:
        active = next(iter(wells_out), "")
    return {
        "active_well": active,
        "global_defaults": defaults,
        "wells": wells_out,
    }


def build_model_config(
    payload: dict[str, Any],
    *,
    apply_sekiguchi_override: bool | None = None,
    thermal_mixing_override: str | None = None,
) -> tuple[BasinModelConfig, np.ndarray, np.ndarray, dict[str, SourceRockSpec]]:
    """Convert serialized JSON/YAML payload into strongly-typed BasinModelConfig + observed Ro arrays."""
    data = normalize_payload(payload)
    opts = data["options"]
    lith_lib = build_lithology_library(data.get("lithology_library"))
    fluid_consts = FluidRockConstants.from_dict(data.get("fluid_constants"))
    kin_presets = build_kinetic_presets(data.get("kinetic_presets"))

    thermal_mixing = thermal_mixing_override or str(opts.get("thermal_mixing", "geometric"))
    apply_sek = bool(opts.get("apply_sekiguchi_temp_corr", True)) if apply_sekiguchi_override is None else bool(apply_sekiguchi_override)
    apply_water_corr = (
        False
        if apply_sekiguchi_override is False
        else bool(opts.get("apply_water_k_temp_corr", apply_sek))
    )

    source_specs: dict[str, SourceRockSpec] = {}
    for row in data.get("source_rocks", []):
        fm = str(row.get("formation", "")).strip()
        if not fm:
            continue
        toc = float(row.get("toc_wt_pct", 0.0))
        if toc <= 0.0:
            continue
        kin = str(row.get("kinetic_name") or "Type II (Burnham '89)")
        if kin not in kin_presets:
            raise ValueError(f"未知的干酪根动力学模型：{kin}")
        hi_raw = _to_float_or_none(row.get("hi_mg_g"))
        exp_thresh = float(row.get("expulsion_sat_threshold", 0.10))
        source_specs[fm] = SourceRockSpec(
            toc_wt_pct=toc,
            kinetic_name=kin,
            hi_mg_g=hi_raw,
            expulsion_sat_threshold=exp_thresh,
        )

    events: list[LayerEvent] = []
    for item in data["events"]:
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError("存在层名为空的地层事件。")
        ev_type = str(item.get("event_type", "F")).strip().upper()
        begin_age = float(item["begin_age_ma"])
        if ev_type == "F":
            mix_raw = item.get("lithology_mix") or {}
            clean_mix = {k: float(v) for k, v in mix_raw.items() if k in lith_lib and float(v) > 0.0}
            if not clean_mix:
                raise ValueError(f"地层 '{name}' 至少需要一种含量大于 0 的岩性组分。")
            lith = mix_lithologies(name, clean_mix, lith_lib, thermal_mixing=thermal_mixing)
            top_d = _to_float_or_none(item.get("top_depth_m"))
            thick = _to_float_or_none(item.get("present_thick_m"))
            if thick is None or thick <= 0.0:
                raise ValueError(f"地层 '{name}' 的现今厚度必须大于 0。")
            events.append(LayerEvent(
                name=name,
                event_type="F",
                begin_age_ma=begin_age,
                top_depth_m=0.0 if top_d is None else top_d,
                present_thick_m=thick,
                eroded_thick_m=None,
                lithology=lith,
                source_rock=source_specs.get(name),
            ))
        elif ev_type == "E":
            erod = _to_float_or_none(item.get("eroded_thick_m"))
            if erod is None or abs(erod) <= 0.0:
                raise ValueError(f"剥蚀事件 '{name}' 的剥蚀厚度必须非零。")
            events.append(LayerEvent(
                name=name,
                event_type="E",
                begin_age_ma=begin_age,
                top_depth_m=None,
                present_thick_m=None,
                eroded_thick_m=erod,
                lithology=None,
                source_rock=None,
            ))
        else:
            raise ValueError(f"层位 '{name}' 的事件类型 '{ev_type}' 无效，仅支持 F 或 E。")

    hf_rows = data.get("heat_flow_history") or []
    if len(hf_rows) < 1:
        raise ValueError("热流史至少需要 1 个控制点。")
    hf_ages = np.array([float(r["age_ma"]) for r in hf_rows], dtype=float)
    hf_vals = np.array([float(r["heat_flow_mw_m2"]) for r in hf_rows], dtype=float)
    if np.any(hf_vals <= 0.0):
        raise ValueError("基底热流必须全部大于 0 mW/m²。")

    obs_rows = data.get("observed_ro") or []
    obs_tvd = np.array([float(r["tvd_m"]) for r in obs_rows], dtype=float) if obs_rows else np.zeros(0, dtype=float)
    obs_ro = np.array([float(r["ro"]) for r in obs_rows], dtype=float) if obs_rows else np.zeros(0, dtype=float)

    max_dt = float(opts.get("max_dt_ma", 0.20))
    if max_dt <= 0.0:
        raise ValueError("最大时间步长必须大于 0 Ma。")
    target_sub = float(opts.get("target_sublayer_m", 35.0))
    if target_sub <= 0.0:
        raise ValueError("目标子层厚度必须大于 0 m。")
    frac_ratio = float(opts.get("fracture_grad_ratio", 0.85))
    if not (0.5 <= frac_ratio <= 1.0):
        raise ValueError("水力破裂梯度上限比例应在 0.50～1.00 之间。")

    swit_rows = data.get("surface_temp_history") or []
    swit_ages = np.array([float(r["age_ma"]) for r in swit_rows], dtype=float) if swit_rows else None
    swit_vals = np.array([float(r["temp_c"]) for r in swit_rows], dtype=float) if swit_rows else None

    grad_rows = data.get("gradient_history") or []
    grad_ages = np.array([float(r["age_ma"]) for r in grad_rows], dtype=float) if grad_rows else None
    grad_vals = np.array([float(r["gradient_c_per_100m"]) for r in grad_rows], dtype=float) if grad_rows else None

    t_model = str(opts.get("thermal_model", "transient")).strip().lower()
    if t_model not in ("transient", "steady_state", "gradient", "rifting"):
        t_model = "transient"

    config = BasinModelConfig(
        events=events,
        heat_flow_ages_ma=hf_ages,
        heat_flow_mw_m2=hf_vals,
        surface_temp_c=float(opts.get("surface_temp_c", 15.0)),
        surface_temp_ages_ma=swit_ages,
        surface_temp_values_c=swit_vals,
        max_dt_ma=max_dt,
        target_sublayer_m=target_sub,
        min_sublayers_per_fm=max(int(opts.get("min_sublayers_per_fm", 4)), 1),
        apply_sekiguchi_temp_corr=apply_sek,
        apply_water_k_temp_corr=apply_water_corr,
        include_radiogenic_heat=bool(opts.get("include_radiogenic_heat", False)),
        couple_compaction_overpressure=bool(opts.get("couple_compaction_overpressure", True)),
        include_hc_overpressure=bool(opts.get("include_hc_overpressure", True)),
        fracture_grad_ratio=frac_ratio,
        salinity_frac=float(opts.get("salinity_frac", 0.035)),
        calibrate_present_thickness=bool(opts.get("calibrate_present_thickness", True)),
        thickness_calib_tol_m=float(opts.get("thickness_calib_tol_m", 0.15)),
        thickness_calib_max_iter=int(opts.get("thickness_calib_max_iter", 3)),
        thermal_picard_iters=int(opts.get("thermal_picard_iters", 3)),
        fluid_constants=fluid_consts,
        kinetic_presets=kin_presets,
        thermal_model=t_model,
        gradient_c_per_100m=float(opts.get("gradient_c_per_100m", 3.0)),
        gradient_ages_ma=grad_ages,
        gradient_values_c_per_100m=grad_vals,
        rifting_episodes=deepcopy(data.get("rifting_episodes") or default_rifting_episodes()),
        enable_oil_cracking=bool(opts.get("enable_oil_cracking", True)),
        guo_overpressure=GuoOverpressureParams.from_dict(opts.get("guo_overpressure")),
        paleo_pressure_points=[
            PaleoPressurePoint.from_dict(pt) for pt in (data.get("paleo_pressure_points") or []) if isinstance(pt, dict)
        ],
    )
    return config, obs_tvd, obs_ro, source_specs


def estimate_present_hf_from_bht(payload: dict[str, Any]) -> dict[str, float]:
    """Invert optimal present-day basal heat flow (mW/m^2) from recorded observed BHT points."""
    from scipy.optimize import minimize_scalar

    data = normalize_payload(payload)
    bht_rows = data.get("observed_bht") or []
    if not bht_rows:
        raise ValueError("尚未录入实测地温 BHT 数据，请先在「实测地温BHT」表中添加至少 1 个测点。")

    config, _, _, _ = build_model_config(data)
    bht_z = np.array([float(r["tvd_m"]) for r in bht_rows], dtype=float)
    bht_t = np.array([float(r["temp_c"]) for r in bht_rows], dtype=float)

    # Build present-day 1D thermal column from formation events using hydrostatic Athy porosity
    dz_list, phi_list, rho_list, cp_list, km20_list, rad_list = [], [], [], [], [], []
    z_cursor = 0.0
    for ev in config.events:
        if ev.event_type != "F" or ev.lithology is None or not ev.present_thick_m:
            continue
        thick = float(ev.present_thick_m)
        n_sub = max(int(round(thick / max(config.target_sublayer_m, 10.0))), config.min_sublayers_per_fm)
        sub_dz = thick / n_sub
        lith = ev.lithology
        for _ in range(n_sub):
            z_mid = z_cursor + 0.5 * sub_dz
            z_cursor += sub_dz
            phi_val = float(np.clip(lith.phi0 * np.exp(-(lith.compaction_k / 1000.0) * z_mid), 0.01, 0.90)) if lith.phi0 > 1e-6 else 0.0
            dz_list.append(sub_dz)
            phi_list.append(phi_val)
            rho_list.append(lith.rho_matrix)
            cp_list.append(lith.heat_capacity)
            km20_list.append(lith.k_matrix_20)
            rad_list.append(lith.radiogenic_heat if config.include_radiogenic_heat else 0.0)

    if not dz_list:
        raise ValueError("当前井地层表为空，无法构建地温柱反算热流。")

    dz = np.array(dz_list, dtype=float)
    z_bot = np.cumsum(dz)
    z_mid = z_bot - 0.5 * dz
    phi = np.array(phi_list, dtype=float)
    rho_m = np.array(rho_list, dtype=float)
    cp_m = np.array(cp_list, dtype=float)
    k_m20 = np.array(km20_list, dtype=float)
    rad_m = np.array(rad_list, dtype=float)
    t_surf = float(config.surface_temp_c)
    t_init = t_surf + 0.03 * z_mid

    def eval_temp(q_mw: float) -> np.ndarray:
        t_prof, _ = _solve_thermal_step(
            temp_prev=t_init,
            dz=dz,
            phi=phi,
            rho_m=rho_m,
            cp_m=cp_m,
            k_m20=k_m20,
            rad_m=rad_m,
            t_surf=t_surf,
            q_basal_w_m2=q_mw * 1e-3,
            dt_sec=1.0,
            apply_temp_corr=config.apply_sekiguchi_temp_corr,
            apply_water_temp_corr=config.apply_water_k_temp_corr,
            constants=config.fluid_constants,
            picard_iters=max(config.thermal_picard_iters, 4),
            steady_state=True,
        )
        return t_prof

    def loss(q_mw: float) -> float:
        t_prof = eval_temp(q_mw)
        sim_bht = np.interp(bht_z, z_mid, t_prof)
        return float(np.mean((sim_bht - bht_t) ** 2))

    opt = minimize_scalar(loss, bounds=(10.0, 220.0), method="bounded")
    best_q = float(opt.x)
    t_best = eval_temp(best_q)
    sim_bht = np.interp(bht_z, z_mid, t_best)
    rmse = float(np.sqrt(np.mean((sim_bht - bht_t) ** 2)))
    return {
        "present_heat_flow_mw_m2": round(best_q, 2),
        "bht_rmse_c": round(rmse, 2),
        "bht_count": len(bht_rows),
    }


def import_table_rows_from_file(path: str | Path) -> list[list[str]]:
    """Read tabular rows (as strings) from CSV, TXT (tab/comma/whitespace), or Excel (.xlsx/.xlsm)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"未找到文件：{p}")
    ext = p.suffix.lower()
    rows: list[list[str]] = []
    if ext in (".xlsx", ".xlsm"):
        import openpyxl

        wb = openpyxl.load_workbook(p, data_only=True)
        ws = wb.active
        for row in ws.iter_rows(values_only=True):
            vals = ["" if v is None else str(v).strip() for v in row]
            if any(vals):
                rows.append(vals)
    else:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        sample = raw[:2048]
        delim = "\t" if "\t" in sample else ("," if "," in sample else None)
        if delim is not None:
            reader = csv.reader(raw.splitlines(), delimiter=delim)
            for r in reader:
                vals = [c.strip() for c in r]
                if any(vals):
                    rows.append(vals)
        else:
            for line in raw.splitlines():
                vals = line.strip().split()
                if vals:
                    rows.append(vals)
    return rows


def export_table_rows_to_file(path: str | Path, headers: list[str], rows: list[list[str]]) -> Path:
    """Write tabular headers + rows to CSV or Excel (.xlsx)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(headers)
        for r in rows:
            parsed: list[Any] = []
            for cell in r:
                txt = str(cell).strip()
                if not txt:
                    parsed.append("")
                else:
                    try:
                        parsed.append(float(txt))
                    except ValueError:
                        parsed.append(txt)
            ws.append(parsed)
        wb.save(p)
    else:
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in rows:
                writer.writerow(r)
    return p


def _pack_snapshots(prefix: str, items: list[np.ndarray], store: dict[str, np.ndarray]) -> None:
    lengths = np.array([len(a) for a in items], dtype=np.int32)
    flat = np.concatenate(items) if any(len(a) for a in items) else np.zeros(0, dtype=float)
    store[f"{prefix}_lengths"] = lengths
    store[f"{prefix}_flat"] = flat


def _unpack_snapshots(prefix: str, data: Any) -> list[np.ndarray]:
    lengths = data[f"{prefix}_lengths"]
    flat = data[f"{prefix}_flat"]
    out: list[np.ndarray] = []
    pos = 0
    for n in lengths:
        n_int = int(n)
        out.append(np.array(flat[pos:pos + n_int], dtype=float))
        pos += n_int
    return out


def save_simulation_npz(
    path: Path,
    result: BasinSimulationResult,
    obs_tvd: np.ndarray,
    obs_ro: np.ndarray,
    result_no_sekiguchi: BasinSimulationResult | None = None,
    obs_bht_tvd: np.ndarray | None = None,
    obs_bht_temp: np.ndarray | None = None,
) -> None:
    store: dict[str, np.ndarray] = {
        "ages_ma": result.ages_ma,
        "formation_names": np.array(result.formation_names, dtype=object),
        "present_depth_m": result.present_depth_m,
        "present_temp_c": result.present_temp_c,
        "present_ro": result.present_ro,
        "present_phi": result.present_phi,
        "present_k_bulk": result.present_k_bulk,
        "present_op_comp_mpa": result.present_op_comp_mpa,
        "present_op_total_mpa": result.present_op_total_mpa,
        "present_pp_mpa": result.present_pp_mpa,
        "present_hydro_mpa": result.present_hydro_mpa,
        "present_litho_mpa": result.present_litho_mpa,
        "present_pc": result.present_pc,
        "present_op_guo_mpa": result.present_op_guo_mpa,
        "present_pp_guo_mpa": result.present_pp_guo_mpa,
        "present_pc_guo": result.present_pc_guo,
        "present_op_guo_unconstrained_mpa": result.present_op_guo_unconstrained_mpa,
        "present_pp_guo_unconstrained_mpa": result.present_pp_guo_unconstrained_mpa,
        "present_pc_guo_unconstrained": result.present_pc_guo_unconstrained,
        "present_formation_idx": result.present_formation_idx,
        "obs_tvd": obs_tvd,
        "obs_ro": obs_ro,
        "obs_bht_tvd": np.asarray(obs_bht_tvd if obs_bht_tvd is not None else [], dtype=float),
        "obs_bht_temp": np.asarray(obs_bht_temp if obs_bht_temp is not None else [], dtype=float),
        "has_no_sekiguchi": np.array([1 if result_no_sekiguchi is not None else 0], dtype=np.int8),
    }
    for attr, key in (
        ("snapshot_depths_m", "snap_depths"),
        ("snapshot_temps_c", "snap_temps"),
        ("snapshot_ro", "snap_ro"),
        ("snapshot_phi", "snap_phi"),
        ("snapshot_op_comp_mpa", "snap_op_comp"),
        ("snapshot_op_total_mpa", "snap_op_total"),
        ("snapshot_pp_mpa", "snap_pp"),
        ("snapshot_pc", "snap_pc"),
        ("snapshot_op_guo_mpa", "snap_op_guo"),
        ("snapshot_pp_guo_mpa", "snap_pp_guo"),
        ("snapshot_pc_guo", "snap_pc_guo"),
        ("snapshot_op_guo_unconstrained_mpa", "snap_op_guo_unc"),
        ("snapshot_pp_guo_unconstrained_mpa", "snap_pp_guo_unc"),
        ("snapshot_pc_guo_unconstrained", "snap_pc_guo_unc"),
    ):
        _pack_snapshots(key, getattr(result, attr), store)

    trace_fields = (
        "depth_top_m", "depth_mid_m", "depth_base_m",
        "temp_mid_c", "ro_top", "ro_mid", "ro_base",
        "tr_mid", "gen_mg_g_toc", "gen_rate_mg_g_toc_ma", "expelled_mg_g_toc",
        "oil_gen_mg_g_toc", "gas_gen_mg_g_toc", "sec_gas_mg_g_toc",
        "oil_gen_rate_mg_g_toc_ma", "gas_gen_rate_mg_g_toc_ma",
        "oil_expelled_mg_g_toc", "gas_expelled_mg_g_toc",
        "overpressure_comp_mpa", "overpressure_total_mpa",
        "pore_pressure_mpa", "hydrostatic_mpa", "lithostatic_mpa", "pressure_coeff",
        "overpressure_guo_mpa", "pore_pressure_guo_mpa", "pressure_coeff_guo",
        "overpressure_guo_unconstrained_mpa", "pore_pressure_guo_unconstrained_mpa", "pressure_coeff_guo_unconstrained",
    )
    for idx, fm in enumerate(result.formation_names):
        trc = result.horizon_traces[fm]
        for field in trace_fields:
            store[f"trc_{idx}_{field}"] = getattr(trc, field)

    if result_no_sekiguchi is not None:
        store["nosek_present_depth_m"] = result_no_sekiguchi.present_depth_m
        store["nosek_present_temp_c"] = result_no_sekiguchi.present_temp_c
        store["nosek_present_ro"] = result_no_sekiguchi.present_ro

    np.savez_compressed(path, **store)


def load_simulation_bundle(run_dir: str | Path) -> tuple[dict[str, Any], BasinSimulationResult, np.ndarray, np.ndarray, BasinSimulationResult | None]:
    folder = Path(run_dir).resolve()
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary.get("artifact") != "basin_modeling" or summary.get("status") != "completed":
        raise ValueError("1D 盆地模拟成果尚未完成或格式不匹配。")
    npz_path = folder / "simulation_data.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"缺少模拟结果数据文件：{npz_path}")

    with np.load(npz_path, allow_pickle=True) as data:
        ages_ma = np.array(data["ages_ma"], dtype=float)
        formation_names = [str(x) for x in data["formation_names"].tolist()]
        trace_fields = (
            "depth_top_m", "depth_mid_m", "depth_base_m",
            "temp_mid_c", "ro_top", "ro_mid", "ro_base",
            "tr_mid", "gen_mg_g_toc", "gen_rate_mg_g_toc_ma", "expelled_mg_g_toc",
            "overpressure_comp_mpa", "overpressure_total_mpa",
            "pore_pressure_mpa", "hydrostatic_mpa", "lithostatic_mpa", "pressure_coeff",
        )
        opt_oil_gas_fields = (
            "oil_gen_mg_g_toc", "gas_gen_mg_g_toc", "sec_gas_mg_g_toc",
            "oil_gen_rate_mg_g_toc_ma", "gas_gen_rate_mg_g_toc_ma",
            "oil_expelled_mg_g_toc", "gas_expelled_mg_g_toc",
            "overpressure_guo_mpa", "pore_pressure_guo_mpa", "pressure_coeff_guo",
            "overpressure_guo_unconstrained_mpa", "pore_pressure_guo_unconstrained_mpa", "pressure_coeff_guo_unconstrained",
        )
        traces: dict[str, HorizonTrace] = {}
        for idx, fm in enumerate(formation_names):
            kwargs = {field: np.array(data[f"trc_{idx}_{field}"], dtype=float) for field in trace_fields}
            for field in opt_oil_gas_fields:
                k = f"trc_{idx}_{field}"
                if k in data:
                    kwargs[field] = np.array(data[k], dtype=float)
                elif field == "pore_pressure_guo_mpa":
                    kwargs[field] = kwargs["hydrostatic_mpa"].copy()
                elif field == "pressure_coeff_guo":
                    kwargs[field] = np.ones_like(ages_ma)
                elif field == "overpressure_guo_unconstrained_mpa":
                    kwargs[field] = kwargs["overpressure_guo_mpa"].copy()
                elif field == "pore_pressure_guo_unconstrained_mpa":
                    kwargs[field] = kwargs["pore_pressure_guo_mpa"].copy()
                elif field == "pressure_coeff_guo_unconstrained":
                    kwargs[field] = kwargs["pressure_coeff_guo"].copy()
                else:
                    kwargs[field] = np.zeros_like(ages_ma)
            traces[fm] = HorizonTrace(name=fm, ages_ma=ages_ma, **kwargs)

        snap_depths = _unpack_snapshots("snap_depths", data)
        snap_op_guo = _unpack_snapshots("snap_op_guo", data) if "snap_op_guo_lengths" in data else [np.zeros_like(z) for z in snap_depths]
        snap_pp_guo = _unpack_snapshots("snap_pp_guo", data) if "snap_pp_guo_lengths" in data else _unpack_snapshots("snap_pp", data)
        snap_pc_guo = _unpack_snapshots("snap_pc_guo", data) if "snap_pc_guo_lengths" in data else [np.ones_like(z) for z in snap_depths]
        snap_op_guo_unc = _unpack_snapshots("snap_op_guo_unc", data) if "snap_op_guo_unc_lengths" in data else snap_op_guo
        snap_pp_guo_unc = _unpack_snapshots("snap_pp_guo_unc", data) if "snap_pp_guo_unc_lengths" in data else snap_pp_guo
        snap_pc_guo_unc = _unpack_snapshots("snap_pc_guo_unc", data) if "snap_pc_guo_unc_lengths" in data else snap_pc_guo
        present_hydro = np.array(data["present_hydro_mpa"], dtype=float)
        present_op_guo = np.array(data["present_op_guo_mpa"], dtype=float) if "present_op_guo_mpa" in data else np.zeros_like(present_hydro)
        present_pp_guo = np.array(data["present_pp_guo_mpa"], dtype=float) if "present_pp_guo_mpa" in data else present_hydro.copy()
        present_pc_guo = np.array(data["present_pc_guo"], dtype=float) if "present_pc_guo" in data else np.ones_like(present_hydro)

        result = BasinSimulationResult(
            ages_ma=ages_ma,
            formation_names=formation_names,
            horizon_traces=traces,
            snapshot_depths_m=snap_depths,
            snapshot_temps_c=_unpack_snapshots("snap_temps", data),
            snapshot_ro=_unpack_snapshots("snap_ro", data),
            snapshot_phi=_unpack_snapshots("snap_phi", data),
            snapshot_op_comp_mpa=_unpack_snapshots("snap_op_comp", data),
            snapshot_op_total_mpa=_unpack_snapshots("snap_op_total", data),
            snapshot_pp_mpa=_unpack_snapshots("snap_pp", data),
            snapshot_pc=_unpack_snapshots("snap_pc", data),
            present_depth_m=np.array(data["present_depth_m"], dtype=float),
            present_temp_c=np.array(data["present_temp_c"], dtype=float),
            present_ro=np.array(data["present_ro"], dtype=float),
            present_phi=np.array(data["present_phi"], dtype=float),
            present_k_bulk=np.array(data["present_k_bulk"], dtype=float),
            present_op_comp_mpa=np.array(data["present_op_comp_mpa"], dtype=float),
            present_op_total_mpa=np.array(data["present_op_total_mpa"], dtype=float),
            present_pp_mpa=np.array(data["present_pp_mpa"], dtype=float),
            present_hydro_mpa=present_hydro,
            present_litho_mpa=np.array(data["present_litho_mpa"], dtype=float),
            present_pc=np.array(data["present_pc"], dtype=float),
            present_formation_idx=np.array(data["present_formation_idx"], dtype=int),
            present_thickness_check=list(summary.get("thickness_check", [])),
            snapshot_op_guo_mpa=snap_op_guo,
            snapshot_pp_guo_mpa=snap_pp_guo,
            snapshot_pc_guo=snap_pc_guo,
            snapshot_op_guo_unconstrained_mpa=snap_op_guo_unc,
            snapshot_pp_guo_unconstrained_mpa=snap_pp_guo_unc,
            snapshot_pc_guo_unconstrained=snap_pc_guo_unc,
            present_op_guo_mpa=present_op_guo,
            present_pp_guo_mpa=present_pp_guo,
            present_pc_guo=present_pc_guo,
            present_op_guo_unconstrained_mpa=np.array(data["present_op_guo_unconstrained_mpa"], dtype=float) if "present_op_guo_unconstrained_mpa" in data else present_op_guo.copy(),
            present_pp_guo_unconstrained_mpa=np.array(data["present_pp_guo_unconstrained_mpa"], dtype=float) if "present_pp_guo_unconstrained_mpa" in data else present_pp_guo.copy(),
            present_pc_guo_unconstrained=np.array(data["present_pc_guo_unconstrained"], dtype=float) if "present_pc_guo_unconstrained" in data else present_pc_guo.copy(),
            paleo_pressure_diagnostics=list(summary.get("paleo_pressure_diagnostics", [])),
            guo_meta=dict(summary.get("guo_meta", {})),
        )
        obs_tvd = np.array(data["obs_tvd"], dtype=float)
        obs_ro = np.array(data["obs_ro"], dtype=float)

        result_no_sek = None
        if int(data["has_no_sekiguchi"][0]) == 1:
            result_no_sek = BasinSimulationResult(
                ages_ma=ages_ma,
                formation_names=formation_names,
                horizon_traces={},
                snapshot_depths_m=[],
                snapshot_temps_c=[],
                snapshot_ro=[],
                snapshot_phi=[],
                snapshot_op_comp_mpa=[],
                snapshot_op_total_mpa=[],
                snapshot_pp_mpa=[],
                snapshot_pc=[],
                present_depth_m=np.array(data["nosek_present_depth_m"], dtype=float),
                present_temp_c=np.array(data["nosek_present_temp_c"], dtype=float),
                present_ro=np.array(data["nosek_present_ro"], dtype=float),
                present_phi=np.zeros(0),
                present_k_bulk=np.zeros(0),
                present_op_comp_mpa=np.zeros(0),
                present_op_total_mpa=np.zeros(0),
                present_pp_mpa=np.zeros(0),
                present_hydro_mpa=np.zeros(0),
                present_litho_mpa=np.zeros(0),
                present_pc=np.zeros(0),
                present_formation_idx=np.zeros(0, dtype=int),
                present_thickness_check=[],
            )
    return summary, result, obs_tvd, obs_ro, result_no_sek


def load_observed_bht(run_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load optional observed BHT arrays (tvd_m, temp_c) from simulation_data.npz."""
    npz_path = Path(run_dir).resolve() / "simulation_data.npz"
    if not npz_path.is_file():
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    with np.load(npz_path, allow_pickle=True) as data:
        if "obs_bht_tvd" in data and "obs_bht_temp" in data:
            return np.array(data["obs_bht_tvd"], dtype=float), np.array(data["obs_bht_temp"], dtype=float)
    return np.zeros(0, dtype=float), np.zeros(0, dtype=float)


def export_excel_workbook(run_dir: str | Path, target_xlsx: str | Path) -> Path:
    """Export a multi-sheet Excel report workbook consolidating summary, thickness, profiles, evolution, and Ro."""
    import openpyxl

    folder = Path(run_dir).resolve()
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    out_path = Path(target_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "摘要与指标"
    th = summary.get("thermal_summary", {})
    ro = summary.get("ro_calibration", {})
    ws_sum.append(["指标项", "数值"])
    ws_sum.append(["模拟井名", summary.get("well_name", "")])
    ws_sum.append(["生成时间", summary.get("created_at", "")])
    ws_sum.append(["0 Ma 最大厚度误差 (m)", summary.get("max_thickness_error_m", 0.0)])
    ws_sum.append(["现今底界深度 (m)", th.get("bottom_depth_m", 0.0)])
    ws_sum.append(["现今底界温度 (°C)", th.get("bottom_temp_c", 0.0)])
    ws_sum.append(["平均地温梯度 (°C/100m)", th.get("avg_geothermal_gradient_c_per_100m", 0.0)])
    ws_sum.append(["无 Sekiguchi 校正底界温度 (°C)", th.get("bottom_temp_no_sekiguchi_c")])
    ws_sum.append(["实测 Ro 点数", ro.get("count", 0)])
    ws_sum.append(["Ro 拟合 RMSE (%)", ro.get("rmse")])
    ws_sum.append(["Ro 拟合 MAE (%)", ro.get("mae")])
    ws_sum.append(["Ro 平均偏差 (%)", ro.get("bias")])

    ws_thk = wb.create_sheet("0Ma厚度校验")
    ws_thk.append(["地层", "目标厚度 (m)", "模拟厚度 (m)", "误差 (m)"])
    for row in summary.get("thickness_check", []):
        ws_thk.append([row["formation"], row["target_thick_m"], row["simulated_thick_m"], row["diff_m"]])

    ws_op = wb.create_sheet("古压力摘要")
    ws_op.append(["地层", "峰值超压 (MPa)", "峰值年龄 (Ma)", "欠压实 (MPa)", "生烃增量 (MPa)", "0Ma超压 (MPa)", "0Ma压力系数"])
    for row in summary.get("overpressure_summary", []):
        ws_op.append([
            row["formation"], row["peak_overpressure_mpa"], row["peak_age_ma"],
            row["peak_compaction_mpa"], row["peak_hc_increment_mpa"],
            row["present_overpressure_mpa"], row["present_pressure_coeff"],
        ])

    def copy_csv_sheet(csv_name: str, sheet_title: str) -> None:
        csv_path = folder / csv_name
        if not csv_path.is_file():
            return
        ws = wb.create_sheet(sheet_title)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r_idx, row in enumerate(csv.reader(f)):
                if r_idx == 0:
                    ws.append(row)
                else:
                    parsed = []
                    for cell in row:
                        try:
                            parsed.append(float(cell))
                        except ValueError:
                            parsed.append(cell)
                    ws.append(parsed)

    copy_csv_sheet("present_profile.csv", "现今垂向剖面")
    copy_csv_sheet("horizon_evolution.csv", "各层演化史")
    if summary.get("files", {}).get("ro_calibration_csv"):
        copy_csv_sheet(summary["files"]["ro_calibration_csv"], "实测Ro标定")

    wb.save(out_path)
    return out_path


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip()).strip("_")
    return cleaned[:40] or "well"


def _eval_ro_metrics(res: BasinSimulationResult, obs_tvd: np.ndarray, obs_ro: np.ndarray) -> dict[str, Any]:
    if len(obs_tvd) == 0 or len(obs_ro) == 0:
        return {"count": 0, "rmse": None, "mae": None, "bias": None, "points": []}
    pred = np.interp(obs_tvd, res.present_depth_m, res.present_ro)
    err = pred - obs_ro
    return {
        "count": int(len(obs_tvd)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "points": [
            {"tvd_m": float(z), "obs_ro": float(r_o), "sim_ro": float(r_s), "diff": float(r_s - r_o)}
            for z, r_o, r_s in zip(obs_tvd, obs_ro, pred)
        ],
    }


def run_basin_job(
    payload: dict[str, Any],
    output_root: str | Path,
    *,
    export_formats: tuple[str, ...] = ("png",),
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run 1D coupled basin model and save JSON summary, CSV evolution tables, NPZ, and figures."""
    def emit(msg: str) -> None:
        if progress is not None:
            progress(msg)

    data = normalize_payload(payload)
    opts = data["options"]
    emit("正在解析地层、岩性配比、热流史与动力学参数…")
    cfg, obs_tvd, obs_ro, source_specs = build_model_config(data)

    emit("正在执行 1D 埋藏-压实-瞬态热演化-成熟度-古压力耦合正演…")
    res = run_1d_basin_model(cfg)

    res_nosek: BasinSimulationResult | None = None
    if bool(opts.get("compare_without_sekiguchi", True)) and cfg.apply_sekiguchi_temp_corr:
        emit("正在计算无 Sekiguchi 温度校正对照模型…")
        cfg_nosek, _, _, _ = build_model_config(
            data,
            apply_sekiguchi_override=False,
            thermal_mixing_override="harmonic",
        )
        res_nosek = run_1d_basin_model(cfg_nosek)

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_safe_slug(data['well_name'])}"
    out_dir = Path(output_root).resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    emit("正在保存演化数据表与图件…")
    present_csv = out_dir / "present_profile.csv"
    with present_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "formation", "depth_m", "temp_c", "easy_ro_pct", "porosity_frac",
            "k_bulk_w_mk", "overpressure_comp_mpa", "overpressure_total_mpa",
            "pore_pressure_mpa", "hydrostatic_mpa", "lithostatic_mpa", "pressure_coeff",
            "overpressure_guo_mpa", "pore_pressure_guo_mpa", "pressure_coeff_guo",
        ])
        for i in range(len(res.present_depth_m)):
            fm_idx = int(res.present_formation_idx[i])
            fm_name = res.formation_names[fm_idx] if 0 <= fm_idx < len(res.formation_names) else ""
            op_g = res.present_op_guo_mpa[i] if i < len(res.present_op_guo_mpa) else 0.0
            pp_g = res.present_pp_guo_mpa[i] if i < len(res.present_pp_guo_mpa) else res.present_hydro_mpa[i]
            pc_g = res.present_pc_guo[i] if i < len(res.present_pc_guo) else 1.0
            writer.writerow([
                fm_name,
                f"{res.present_depth_m[i]:.4f}",
                f"{res.present_temp_c[i]:.4f}",
                f"{res.present_ro[i]:.6f}",
                f"{res.present_phi[i]:.6f}",
                f"{res.present_k_bulk[i]:.5f}",
                f"{res.present_op_comp_mpa[i]:.5f}",
                f"{res.present_op_total_mpa[i]:.5f}",
                f"{res.present_pp_mpa[i]:.5f}",
                f"{res.present_hydro_mpa[i]:.5f}",
                f"{res.present_litho_mpa[i]:.5f}",
                f"{res.present_pc[i]:.5f}",
                f"{op_g:.5f}",
                f"{pp_g:.5f}",
                f"{pc_g:.5f}",
            ])

    evo_csv = out_dir / "horizon_evolution.csv"
    with evo_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "formation", "age_ma", "depth_top_m", "depth_mid_m", "depth_base_m",
            "temp_mid_c", "ro_top", "ro_mid", "ro_base", "tr_mid",
            "gen_mg_g_toc", "gen_rate_mg_g_toc_ma", "expelled_mg_g_toc",
            "oil_gen_mg_g_toc", "gas_gen_mg_g_toc", "sec_gas_mg_g_toc",
            "oil_gen_rate_mg_g_toc_ma", "gas_gen_rate_mg_g_toc_ma",
            "oil_expelled_mg_g_toc", "gas_expelled_mg_g_toc",
            "overpressure_comp_mpa", "overpressure_total_mpa",
            "pore_pressure_mpa", "hydrostatic_mpa", "lithostatic_mpa", "pressure_coeff",
            "overpressure_guo_mpa", "pore_pressure_guo_mpa", "pressure_coeff_guo",
            "overpressure_guo_unconstrained_mpa",
        ])
        for fm in res.formation_names:
            trc = res.horizon_traces[fm]
            for i in range(len(trc.ages_ma)):
                if not np.isfinite(trc.depth_mid_m[i]):
                    continue
                op_g = trc.overpressure_guo_mpa[i] if i < len(trc.overpressure_guo_mpa) else 0.0
                pp_g = trc.pore_pressure_guo_mpa[i] if i < len(trc.pore_pressure_guo_mpa) else trc.hydrostatic_mpa[i]
                pc_g = trc.pressure_coeff_guo[i] if i < len(trc.pressure_coeff_guo) else 1.0
                op_gu = trc.overpressure_guo_unconstrained_mpa[i] if i < len(trc.overpressure_guo_unconstrained_mpa) else op_g
                writer.writerow([
                    fm,
                    f"{trc.ages_ma[i]:.4f}",
                    f"{trc.depth_top_m[i]:.3f}",
                    f"{trc.depth_mid_m[i]:.3f}",
                    f"{trc.depth_base_m[i]:.3f}",
                    f"{trc.temp_mid_c[i]:.3f}",
                    f"{trc.ro_top[i]:.5f}",
                    f"{trc.ro_mid[i]:.5f}",
                    f"{trc.ro_base[i]:.5f}",
                    f"{trc.tr_mid[i]:.6f}",
                    f"{trc.gen_mg_g_toc[i]:.4f}",
                    f"{trc.gen_rate_mg_g_toc_ma[i]:.4f}",
                    f"{trc.expelled_mg_g_toc[i]:.4f}",
                    f"{trc.oil_gen_mg_g_toc[i]:.4f}",
                    f"{trc.gas_gen_mg_g_toc[i]:.4f}",
                    f"{trc.sec_gas_mg_g_toc[i]:.4f}",
                    f"{trc.oil_gen_rate_mg_g_toc_ma[i]:.4f}",
                    f"{trc.gas_gen_rate_mg_g_toc_ma[i]:.4f}",
                    f"{trc.oil_expelled_mg_g_toc[i]:.4f}",
                    f"{trc.gas_expelled_mg_g_toc[i]:.4f}",
                    f"{trc.overpressure_comp_mpa[i]:.4f}",
                    f"{trc.overpressure_total_mpa[i]:.4f}",
                    f"{trc.pore_pressure_mpa[i]:.4f}",
                    f"{trc.hydrostatic_mpa[i]:.4f}",
                    f"{trc.lithostatic_mpa[i]:.4f}",
                    f"{trc.pressure_coeff[i]:.4f}",
                    f"{op_g:.4f}",
                    f"{pp_g:.4f}",
                    f"{pc_g:.4f}",
                    f"{op_gu:.4f}",
                ])

    paleo_csv_name = ""
    if res.paleo_pressure_diagnostics:
        paleo_csv = out_dir / "paleo_pressure_diagnostics.csv"
        paleo_csv_name = paleo_csv.name
        with paleo_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "formation", "age_ma", "end_age_ma", "role", "value_kind", "input_value",
                "target_pp_mpa", "pre_pp_mpa", "post_pp_mpa", "residual_mpa",
                "triggered", "trigger_count", "expelled_oil_mg_g_toc", "expelled_gas_mg_g_toc",
                "status", "message", "note",
            ])
            for rec in res.paleo_pressure_diagnostics:
                writer.writerow([
                    rec.get("formation", ""),
                    rec.get("age_ma", ""),
                    "" if rec.get("end_age_ma") is None else rec.get("end_age_ma"),
                    rec.get("role", ""),
                    rec.get("value_kind", ""),
                    rec.get("value", ""),
                    "" if rec.get("target_pp_mpa") is None else rec.get("target_pp_mpa"),
                    "" if rec.get("pre_pp_mpa") is None else rec.get("pre_pp_mpa"),
                    "" if rec.get("post_pp_mpa") is None else rec.get("post_pp_mpa"),
                    "" if rec.get("residual_mpa") is None else rec.get("residual_mpa"),
                    rec.get("triggered", False),
                    rec.get("trigger_count", 0),
                    rec.get("expelled_oil_mg_g_toc", 0.0),
                    rec.get("expelled_gas_mg_g_toc", 0.0),
                    rec.get("status", ""),
                    rec.get("message", ""),
                    rec.get("note", ""),
                ])

    ro_cal = _eval_ro_metrics(res, obs_tvd, obs_ro)
    ro_cal_nosek = _eval_ro_metrics(res_nosek, obs_tvd, obs_ro) if res_nosek is not None else None
    ro_csv_name = ""
    if len(obs_tvd) > 0:
        ro_csv = out_dir / "ro_calibration.csv"
        ro_csv_name = ro_csv.name
        pred_nosek = np.interp(obs_tvd, res_nosek.present_depth_m, res_nosek.present_ro) if res_nosek is not None else None
        with ro_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tvd_m", "obs_ro", "sim_ro", "diff", "sim_ro_no_sekiguchi"])
            for idx, pt in enumerate(ro_cal["points"]):
                ns_val = f"{pred_nosek[idx]:.5f}" if pred_nosek is not None else ""
                writer.writerow([f"{pt['tvd_m']:.3f}", f"{pt['obs_ro']:.4f}", f"{pt['sim_ro']:.5f}", f"{pt['diff']:+.5f}", ns_val])

    bht_rows = data.get("observed_bht") or []
    obs_bht_tvd = np.array([float(r["tvd_m"]) for r in bht_rows], dtype=float) if bht_rows else np.zeros(0, dtype=float)
    obs_bht_temp = np.array([float(r["temp_c"]) for r in bht_rows], dtype=float) if bht_rows else np.zeros(0, dtype=float)

    bht_cal: dict[str, Any] = {"count": 0, "rmse": None, "mae": None, "bias": None, "points": []}
    if len(obs_bht_tvd) > 0:
        pred_t = np.interp(obs_bht_tvd, res.present_depth_m, res.present_temp_c)
        err_t = pred_t - obs_bht_temp
        bht_cal = {
            "count": int(len(obs_bht_tvd)),
            "rmse": float(np.sqrt(np.mean(err_t ** 2))),
            "mae": float(np.mean(np.abs(err_t))),
            "bias": float(np.mean(err_t)),
            "points": [
                {"tvd_m": float(z), "obs_temp_c": float(t_o), "sim_temp_c": float(t_s), "diff_c": float(t_s - t_o)}
                for z, t_o, t_s in zip(obs_bht_tvd, obs_bht_temp, pred_t)
            ],
        }

    save_simulation_npz(
        out_dir / "simulation_data.npz",
        res,
        obs_tvd,
        obs_ro,
        res_nosek,
        obs_bht_tvd=obs_bht_tvd,
        obs_bht_temp=obs_bht_temp,
    )

    source_formations = [fm for fm in res.formation_names if fm in source_specs]
    primary_source = source_formations[0] if source_formations else res.formation_names[-1]
    primary_kin_label = source_specs[primary_source].kinetic_name if primary_source in source_specs else "Burnham '89"

    configured_targets = [fm for fm in opts.get("overpressure_target_formations", []) if fm in res.horizon_traces]
    if not configured_targets:
        configured_targets = list(source_formations) or res.formation_names[-min(3, len(res.formation_names)):]

    generated_figures: dict[str, str] = {}
    formats = tuple(dict.fromkeys(fmt.lower().lstrip(".") for fmt in export_formats if fmt)) or ("png",)
    for fmt in formats:
        f1 = out_dir / f"01_埋藏史与热演化_Ro.{fmt}"
        f2 = out_dir / f"02_现今温度与Ro标定拟合.{fmt}"
        f3 = out_dir / f"03_烃源岩生排烃演化_{_safe_slug(primary_source)}.{fmt}"
        f4 = out_dir / f"04_古压力演化史.{fmt}"
        plot_burial_and_maturity(res, f1)
        plot_present_calibration(res, obs_tvd, obs_ro, f2, result_no_sekiguchi=res_nosek)
        plot_source_rock_kinetics(res, primary_source, f3, kinetic_label=primary_kin_label)
        plot_overpressure_history(res, configured_targets, f4)
        if fmt == "png":
            generated_figures = {
                "burial_maturity": f1.name,
                "present_calibration": f2.name,
                "source_rock_kinetics": f3.name,
                "overpressure_history": f4.name,
            }

    z_bot = float(res.present_depth_m[-1]) if len(res.present_depth_m) else 0.0
    t_bot = float(res.present_temp_c[-1]) if len(res.present_temp_c) else 0.0
    t_bot_nosek = float(res_nosek.present_temp_c[-1]) if (res_nosek is not None and len(res_nosek.present_temp_c)) else None
    max_thick_err = max((abs(float(c["diff_m"])) for c in res.present_thickness_check), default=0.0)

    source_summary: list[dict[str, Any]] = []
    for fm in source_formations:
        trc = res.horizon_traces[fm]
        spec = source_specs[fm]
        source_summary.append({
            "formation": fm,
            "kinetic_name": spec.kinetic_name,
            "toc_wt_pct": spec.toc_wt_pct,
            "hi_mg_g": spec.resolve_hi(cfg.kinetic_presets),
            "depth_top_m": float(trc.depth_top_m[-1]),
            "depth_mid_m": float(trc.depth_mid_m[-1]),
            "depth_base_m": float(trc.depth_base_m[-1]),
            "present_temp_mid_c": float(trc.temp_mid_c[-1]),
            "present_ro_top": float(trc.ro_top[-1]),
            "present_ro_mid": float(trc.ro_mid[-1]),
            "present_ro_base": float(trc.ro_base[-1]),
            "present_tr_pct": float(trc.tr_mid[-1] * 100.0),
            "present_gen_mg_g_toc": float(trc.gen_mg_g_toc[-1]),
            "present_expelled_mg_g_toc": float(trc.expelled_mg_g_toc[-1]),
            "present_oil_gen_mg_g_toc": float(trc.oil_gen_mg_g_toc[-1]),
            "present_gas_gen_mg_g_toc": float(trc.gas_gen_mg_g_toc[-1]),
            "present_sec_gas_mg_g_toc": float(trc.sec_gas_mg_g_toc[-1]),
            "present_oil_expelled_mg_g_toc": float(trc.oil_expelled_mg_g_toc[-1]),
            "present_gas_expelled_mg_g_toc": float(trc.gas_expelled_mg_g_toc[-1]),
        })

    op_summary: list[dict[str, Any]] = []
    for fm in res.formation_names:
        trc = res.horizon_traces[fm]
        if not np.any(np.isfinite(trc.overpressure_total_mpa)):
            continue
        idx_pk = int(np.nanargmax(trc.overpressure_total_mpa))
        peak_total = float(trc.overpressure_total_mpa[idx_pk])
        peak_comp = float(trc.overpressure_comp_mpa[idx_pk])
        peak_guo = float(np.nanmax(trc.overpressure_guo_mpa)) if len(trc.overpressure_guo_mpa) and np.any(np.isfinite(trc.overpressure_guo_mpa)) else 0.0
        present_guo = float(trc.overpressure_guo_mpa[-1]) if len(trc.overpressure_guo_mpa) and np.isfinite(trc.overpressure_guo_mpa[-1]) else 0.0
        present_pc_guo = float(trc.pressure_coeff_guo[-1]) if len(trc.pressure_coeff_guo) and np.isfinite(trc.pressure_coeff_guo[-1]) else 1.0
        op_summary.append({
            "formation": fm,
            "peak_overpressure_mpa": peak_total,
            "peak_age_ma": float(trc.ages_ma[idx_pk]),
            "peak_compaction_mpa": peak_comp,
            "peak_hc_increment_mpa": float(peak_total - peak_comp),
            "present_overpressure_mpa": float(trc.overpressure_total_mpa[-1]),
            "present_pressure_coeff": float(trc.pressure_coeff[-1]),
            "peak_guo_overpressure_mpa": peak_guo,
            "present_guo_overpressure_mpa": present_guo,
            "present_guo_pressure_coeff": present_pc_guo,
        })

    summary: dict[str, Any] = {
        "artifact": "basin_modeling",
        "status": "completed",
        "well_name": data["well_name"],
        "run_id": run_id,
        "run_dir": str(out_dir),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "formation_names": res.formation_names,
        "source_formations": source_formations,
        "primary_source_formation": primary_source,
        "primary_kinetic_label": primary_kin_label,
        "target_formations": configured_targets,
        "thickness_check": res.present_thickness_check,
        "max_thickness_error_m": float(max_thick_err),
        "thermal_summary": {
            "apply_sekiguchi_temp_corr": cfg.apply_sekiguchi_temp_corr,
            "surface_temp_c": cfg.surface_temp_c,
            "bottom_depth_m": z_bot,
            "bottom_temp_c": t_bot,
            "avg_geothermal_gradient_c_per_100m": float((t_bot - cfg.surface_temp_c) / (z_bot / 100.0)) if z_bot > 0 else 0.0,
            "bottom_temp_no_sekiguchi_c": t_bot_nosek,
        },
        "ro_calibration": ro_cal,
        "ro_calibration_no_sekiguchi": ro_cal_nosek,
        "bht_calibration": bht_cal,
        "source_rock_summary": source_summary,
        "overpressure_summary": op_summary,
        "paleo_pressure_diagnostics": res.paleo_pressure_diagnostics,
        "guo_meta": res.guo_meta,
        "files": {
            "summary_json": "summary.json",
            "present_profile_csv": present_csv.name,
            "horizon_evolution_csv": evo_csv.name,
            "ro_calibration_csv": ro_csv_name,
            "paleo_pressure_diagnostics_csv": paleo_csv_name,
            "simulation_data_npz": "simulation_data.npz",
            "figures": generated_figures,
        },
        "input_config": data,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    emit("1D 盆地模拟计算与成果导出完成。")
    return out_dir, summary


def export_present_depth_curves_csv(
    result: BasinSimulationResult,
    well_name: str,
    out_csv: str | Path,
) -> tuple[Path, list[dict[str, Any]]]:
    """Export present-day (0 Ma) 1D basin curves to a standard UTF-8 CSV and return WellLibrary curve refs."""
    path = Path(out_csv).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.asarray(result.present_depth_m, dtype=float)
    order = np.argsort(z, kind="stable")
    z = z[order]
    # Deduplicate depths cleanly to satisfy WellLibrary unique-depth contract
    unique_mask = np.ones(len(z), dtype=bool)
    if len(z) > 1:
        unique_mask[1:] = np.diff(np.round(z, 6)) > 0
    idx = order[unique_mask]
    z = np.asarray(result.present_depth_m, dtype=float)[idx]
    pp = np.asarray(result.present_pp_mpa, dtype=float)[idx]
    hydro = np.asarray(result.present_hydro_mpa, dtype=float)[idx]
    op_tot = np.asarray(result.present_op_total_mpa, dtype=float)[idx]
    pc = np.asarray(result.present_pc, dtype=float)[idx]
    temp = np.asarray(result.present_temp_c, dtype=float)[idx]
    ro = np.asarray(result.present_ro, dtype=float)[idx]
    phi_pct = np.asarray(result.present_phi, dtype=float)[idx] * 100.0

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "well",
            "Depth",
            "Pp_basin",
            "Hydrostatic_basin",
            "Overpressure_basin",
            "PressureCoeff_basin",
            "Temp_basin",
            "EasyRo_basin",
            "Porosity_basin",
        ])
        for row_i in range(len(z)):
            writer.writerow([
                well_name,
                f"{float(z[row_i]):.4f}",
                f"{float(pp[row_i]):.6f}",
                f"{float(hydro[row_i]):.6f}",
                f"{float(op_tot[row_i]):.6f}",
                f"{float(pc[row_i]):.6f}",
                f"{float(temp[row_i]):.4f}",
                f"{float(ro[row_i]):.6f}",
                f"{float(phi_pct[row_i]):.4f}",
            ])

    d_min = round(float(np.nanmin(z)), 3) if len(z) else 0.0
    d_max = round(float(np.nanmax(z)), 3) if len(z) else 0.0
    n_rows = int(len(z))
    specs = [
        ("Pp_basin", "Pp_basin", "MPa"),
        ("Overpressure_basin", "Overpressure_basin", "MPa"),
        ("PressureCoeff_basin", "PressureCoeff_basin", "dimensionless"),
        ("Temp_basin", "Temp_basin", "°C"),
        ("EasyRo_basin", "EasyRo_basin", "%"),
        ("Porosity_basin", "Porosity_basin", "%"),
    ]
    curve_refs: list[dict[str, Any]] = []
    for name, col, unit in specs:
        curve_refs.append(
            {
                "name": name,
                "column": col,
                "unit": unit,
                "depth_column": "Depth",
                "depth_unit": "m",
                "path": str(path),
                "well_column": "well",
                "well_value": well_name,
                "role": "derived",
                "method": "basin_1d",
                "rows": n_rows,
                "depth_min": d_min,
                "depth_max": d_max,
            }
        )
    return path, curve_refs
