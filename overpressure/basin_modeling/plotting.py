"""Publication-quality BasinMod-style figures and live industrial previews for 1D Basin Modeling.

Uses Matplotlib's object-oriented Figure API so figures render identically in headless workers
(Agg canvas) and embedded PySide6 FigureCanvasQTAgg widgets without mutating global pyplot state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from .lithology import (
    BASINMOD_LITHOLOGIES,
    FluidRockConstants,
    LITHOLOGY_CN_NAMES,
    LITHOLOGY_COLORS,
    LITHOLOGY_ORDER,
    LithologyProps,
    sekiguchi_matrix_conductivity,
    water_thermal_conductivity,
)
from .solver import BasinSimulationResult


# Unified original Easy%Ro maturity window color palette (shared identically by Burial History, X vs. Time & X vs. Depth)
MATURITY_RO_LEVELS: list[float] = [0.2, 0.5, 0.7, 1.0, 1.3, 2.0, 4.0]
MATURITY_RO_COLORS: list[str] = [
    "#e8f4f8",  # 0.2 - 0.5 未熟（冰浅蓝）
    "#b7e4c7",  # 0.5 - 0.7 早熟（淡薄荷绿）
    "#74c69d",  # 0.7 - 1.0 主生油（青翠绿）
    "#ffd166",  # 1.0 - 1.3 晚生油（暖金黄）
    "#f4a261",  # 1.3 - 2.0 湿气（暖橘橙）
    "#e76f51",  # > 2.0 干气（砖红）
]
MATURITY_RO_ALPHA: float = 0.78
MATURITY_RO_TICKS: list[float] = [0.2, 0.5, 0.7, 1.0, 1.3, 2.0]
MATURITY_RO_TICK_LABELS: list[str] = [
    "0.2 (未熟)",
    "0.5 (早熟)",
    "0.7 (主生油)",
    "1.0 (晚生油)",
    "1.3 (湿气)",
    "2.0 (干气)",
]


def _add_maturity_colorbar(
    fig: Figure,
    target_axes,
    *,
    alpha: float = MATURITY_RO_ALPHA,
    pad: float = 0.025,
    shrink: float = 1.0,
    compact: bool = False,
):
    """Attach a unified right-side Easy%Ro maturity colorbar matching Burial History."""
    cmap = ListedColormap(MATURITY_RO_COLORS)
    norm = BoundaryNorm(MATURITY_RO_LEVELS, len(MATURITY_RO_COLORS))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(
        sm,
        ax=target_axes,
        boundaries=MATURITY_RO_LEVELS,
        spacing="uniform",
        pad=pad,
        shrink=shrink,
    )
    if getattr(cbar, "solids", None) is not None:
        cbar.solids.set_alpha(alpha)
    cbar.set_label("Easy%Ro (%)", fontsize=10.5 if compact else 12.5)
    cbar.set_ticks(MATURITY_RO_TICKS)
    cbar.set_ticklabels(
        ["0.2", "0.5", "0.7", "1.0", "1.3", "2.0"] if compact else MATURITY_RO_TICK_LABELS
    )
    cbar.ax.tick_params(labelsize=9.5 if compact else 11.5)
    return cbar


def _configure_fonts() -> None:
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _style_axis(ax) -> None:
    """Apply clean industrial styling to axes with legible default tick typography."""
    for spine in ("top", "right", "left", "bottom"):
        if spine in ax.spines:
            ax.spines[spine].set_color("#94A3B8")
            ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(colors="#334155", labelsize=11.0)
    ax.set_facecolor("#FFFFFF")


def _save_figure(fig: Figure, out_path: Path, dpi: int = 300) -> None:
    from types import SimpleNamespace

    apply_figure_style(
        fig,
        SimpleNamespace(
            font_family="Microsoft YaHei",
            font_size=13.5,
            axis_label_size=13.5,
            tick_size=11.5,
            annotation_size=11.5,
            colorbar_label_size=12.5,
            colorbar_tick_size=11.5,
            legend_size=10.5,
            title_size=15.0,
            show_title=True,
            title="",
            grid=True,
        ),
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(out_path, dpi=dpi)


def _build_regular_field(
    ages_ma: np.ndarray,
    snap_depths: list[np.ndarray],
    snap_vals: list[np.ndarray],
    z_grid: np.ndarray,
) -> np.ndarray:
    """Interpolate snapshot column arrays onto a regular (depth, age) grid for smooth contour plotting."""
    grid = np.full((len(z_grid), len(ages_ma)), np.nan, dtype=float)
    for t_i, (z_col, v_col) in enumerate(zip(snap_depths, snap_vals)):
        if len(z_col) < 2:
            continue
        z_max = z_col[-1]
        valid = (z_grid >= 0.0) & (z_grid <= z_max)
        if np.any(valid):
            grid[valid, t_i] = np.interp(z_grid[valid], z_col, v_col)
    return grid


def _draw_burial_on_axis(fig: Figure, ax, result: BasinSimulationResult, compact: bool = False) -> None:
    _style_axis(ax)
    max_depth = max(float(np.nanmax(result.present_depth_m)) * 1.04, 100.0)
    z_grid = np.linspace(0.0, max_depth, 200 if compact else 240)
    ro_grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, result.snapshot_ro, z_grid)
    temp_grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, result.snapshot_temps_c, z_grid)

    norm = BoundaryNorm(MATURITY_RO_LEVELS, len(MATURITY_RO_COLORS))
    if np.isfinite(ro_grid).any():
        cf = ax.contourf(
            result.ages_ma,
            z_grid,
            ro_grid,
            levels=MATURITY_RO_LEVELS,
            colors=MATURITY_RO_COLORS,
            norm=norm,
            alpha=0.78,
        )
        cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=1.0)
        cbar.set_label("Easy%Ro (%)", fontsize=10.5 if compact else 12.5)
        cbar.set_ticks(MATURITY_RO_TICKS)
        cbar.set_ticklabels(
            ["0.2", "0.5", "0.7", "1.0", "1.3", "2.0"]
            if compact
            else MATURITY_RO_TICK_LABELS
        )
        cbar.ax.tick_params(labelsize=9.5 if compact else 11.5)

    if np.isfinite(temp_grid).any():
        t_max = float(np.nanmax(temp_grid))
        t_levels = np.arange(40, max(200, int(t_max) + 20), 20)
        valid_levels = [lv for lv in t_levels if float(np.nanmin(temp_grid)) < lv < t_max]
        if valid_levels:
            cs = ax.contour(result.ages_ma, z_grid, temp_grid, levels=valid_levels, colors="#c1121f", linewidths=0.95, linestyles="--")
            for t in ax.clabel(cs, inline=True, fontsize=8.5 if compact else 10.5, fmt="%d°C") or ():
                t._basin_text_role = "contour"

    for idx, fm_name in enumerate(result.formation_names):
        trc = result.horizon_traces[fm_name]
        ax.plot(trc.ages_ma, trc.depth_top_m, color="#1d3557", linewidth=1.15 if compact else 1.4)
        if idx == len(result.formation_names) - 1:
            ax.plot(trc.ages_ma, trc.depth_base_m, color="#1d3557", linewidth=1.35 if compact else 1.6)
        mid_0 = trc.depth_mid_m[-1]
        if np.isfinite(mid_0):
            txt = ax.text(-0.6, mid_0, fm_name, va="center", ha="left", fontsize=9.0 if compact else 11.5, color="#0F172A")
            txt._basin_text_role = "formation"

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlim(float(result.ages_ma[0]) + 1.0, -5.6)
    ax.set_ylim(max_depth, 0.0)
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=11.0 if compact else 13.5)
    ax.set_ylabel("埋深 TVD (m)", fontsize=11.0 if compact else 13.5)
    ax.set_title("1D 埋藏史、地温演化与成熟度 (Easy%Ro)", fontsize=12.0 if compact else 15.0, fontweight="bold", color="#1E3A5F")
    ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")


def build_burial_and_maturity_figure(result: BasinSimulationResult, dpi: int = 120) -> Figure:
    """Build Figure 1: 1D Burial History overlaid with Easy%Ro maturity zones and isotherms."""
    _configure_fonts()
    fig = Figure(figsize=(11, 6.8), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _draw_burial_on_axis(fig, ax, result, compact=False)
    return fig


def plot_burial_and_maturity(result: BasinSimulationResult, out_path: Path, dpi: int = 300) -> None:
    fig = build_burial_and_maturity_figure(result, dpi=dpi)
    _save_figure(fig, out_path, dpi=dpi)


def build_present_calibration_figure(
    result: BasinSimulationResult,
    obs_ro_tvd: np.ndarray | Sequence[float] | None = None,
    obs_ro_val: np.ndarray | Sequence[float] | None = None,
    result_no_sekiguchi: BasinSimulationResult | None = None,
    dpi: int = 120,
) -> Figure:
    """Build Figure 2: Present-day Temperature, Easy%Ro calibration against measured Ro, and Bulk Conductivity/Porosity."""
    _configure_fonts()
    fig = Figure(figsize=(13.5, 6.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(1, 3, sharey=True)
    for a in axes:
        _style_axis(a)
    max_depth = max(float(np.nanmax(result.present_depth_m)) * 1.03, 100.0)

    obs_z = np.asarray(obs_ro_tvd if obs_ro_tvd is not None else [], dtype=float)
    obs_r = np.asarray(obs_ro_val if obs_ro_val is not None else [], dtype=float)

    ax = axes[0]
    ax.plot(result.present_temp_c, result.present_depth_m, color="#d62828", lw=2.0, label="含 Sekiguchi 温度校正")
    if result_no_sekiguchi is not None:
        ax.plot(
            result_no_sekiguchi.present_temp_c,
            result_no_sekiguchi.present_depth_m,
            color="#457b9d",
            lw=1.6,
            ls="--",
            label="无温度校正 (对照)",
        )
    ax.set_xlabel("现今地层温度 (°C)", fontsize=10)
    ax.set_ylabel("垂深 TVD (m)", fontsize=10)
    ax.set_title("现今地温剖面", fontsize=11, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax.legend(fontsize=8.2, loc="lower left")

    ax = axes[1]
    ax.plot(result.present_ro, result.present_depth_m, color="#2a9d8f", lw=2.2, label="模拟 Easy%Ro (含校正)")
    if result_no_sekiguchi is not None:
        ax.plot(
            result_no_sekiguchi.present_ro,
            result_no_sekiguchi.present_depth_m,
            color="#457b9d",
            lw=1.6,
            ls="--",
            label="模拟 Easy%Ro (无校正)",
        )
    if len(obs_z) > 0 and len(obs_z) == len(obs_r):
        ax.scatter(obs_r, obs_z, color="#e63946", edgecolor="#0F172A", s=42, zorder=5, label=f"实测 Ro ({len(obs_z)}点)")
    ax.set_xlabel("镜质体反射率 Ro (%)", fontsize=10)
    ax.set_title("Ro 标定拟合对比", fontsize=11, fontweight="bold", color="#1E3A5F")
    ro_max = float(np.nanmax(result.present_ro)) if len(result.present_ro) else 1.0
    if len(obs_r) > 0:
        ro_max = max(ro_max, float(np.nanmax(obs_r)))
    ax.set_xlim(0.15, max(1.0, ro_max * 1.15))
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax.legend(fontsize=8.2, loc="lower left")

    ax = axes[2]
    ax.plot(result.present_phi * 100.0, result.present_depth_m, color="#264653", lw=1.8, label="孔隙度 (%)")
    ax.set_xlabel("孔隙度 (%)", fontsize=10, color="#264653")
    ax.set_title("现今孔隙度与体热导率", fontsize=11, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax2 = ax.twiny()
    ax2.plot(result.present_k_bulk, result.present_depth_m, color="#e76f51", lw=1.6, ls="-.", label="体热导率 W/(m·K)")
    ax2.set_xlabel("体热导率 W/(m·K)", fontsize=9.5, color="#e76f51")
    ax2.tick_params(labelsize=8.2, colors="#c2410c")

    for fm_name in result.formation_names:
        z_top = result.horizon_traces[fm_name].depth_top_m[-1]
        if not np.isfinite(z_top):
            continue
        for a in axes:
            a.axhline(z_top, color="#94A3B8", lw=0.6, ls=":")
        txt = axes[0].text(float(np.nanmax(result.present_temp_c)) * 0.98, z_top + 22, fm_name, ha="right", va="top", fontsize=10.5, color="#0F172A")
        txt._basin_text_role = "formation"

    axes[0].set_ylim(max_depth, 0.0)
    return fig


def plot_present_calibration(
    result: BasinSimulationResult,
    obs_ro_tvd: np.ndarray,
    obs_ro_val: np.ndarray,
    out_path: Path,
    result_no_sekiguchi: BasinSimulationResult | None = None,
    dpi: int = 300,
) -> None:
    fig = build_present_calibration_figure(
        result=result,
        obs_ro_tvd=obs_ro_tvd,
        obs_ro_val=obs_ro_val,
        result_no_sekiguchi=result_no_sekiguchi,
        dpi=dpi,
    )
    _save_figure(fig, out_path, dpi=dpi)


def build_source_rock_kinetics_figure(
    result: BasinSimulationResult,
    source_fm: str,
    kinetic_label: str = "Burnham '89",
    dpi: int = 120,
) -> Figure:
    """Build Figure 3: Source rock thermal, maturity, TR, generation & expulsion history."""
    _configure_fonts()
    if source_fm not in result.horizon_traces:
        source_fm = result.formation_names[-1]
    trc = result.horizon_traces[source_fm]
    valid = np.isfinite(trc.depth_mid_m)
    ages = trc.ages_ma[valid]

    fig = Figure(figsize=(12, 7.6), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(2, 2, sharex=True)
    for row in axes:
        for a in row:
            _style_axis(a)

    ax = axes[0, 0]
    ax.plot(ages, trc.temp_mid_c[valid], color="#d62828", lw=2.0, label="中部温度 (°C)")
    ax.set_ylabel("温度 (°C)", color="#d62828", fontsize=9.5)
    ax.set_title(f"{source_fm} 温度与埋深演化", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax_r = ax.twinx()
    ax_r.plot(ages, trc.depth_mid_m[valid], color="#1d3557", lw=1.6, ls="--", label="中部埋深 (m)")
    ax_r.invert_yaxis()
    ax_r.set_ylabel("埋深 (m)", color="#1d3557", fontsize=9.5)

    ax = axes[0, 1]
    ax.plot(ages, trc.ro_top[valid], color="#457b9d", lw=1.4, ls="--", label="顶界 Ro")
    ax.plot(ages, trc.ro_mid[valid], color="#2a9d8f", lw=2.2, label="中部 Ro")
    ax.plot(ages, trc.ro_base[valid], color="#e76f51", lw=1.4, ls="-.", label="底界 Ro")
    ax.axhline(0.5, color="#94A3B8", lw=0.8, ls=":")
    ax.axhline(0.7, color="#94A3B8", lw=0.8, ls=":")
    ax.set_ylabel("Easy%Ro (%)", fontsize=9.5)
    ax.set_title(f"{source_fm} 成熟度演化 (Easy%Ro)", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax.legend(fontsize=8.2)

    ax = axes[1, 0]
    ax.plot(ages, trc.tr_mid[valid] * 100.0, color="#f77f00", lw=2.2, label="转化率 TR (%)")
    ax.set_ylabel("干酪根转化率 TR (%)", color="#f77f00", fontsize=9.5)
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=10)
    ax.set_title(f"{source_fm} 生油/生气速率与转化率 ({kinetic_label})", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax_r = ax.twinx()
    has_oil_gas = len(trc.oil_gen_rate_mg_g_toc_ma) == len(trc.ages_ma)
    if has_oil_gas:
        ax_r.fill_between(ages, 0.0, trc.oil_gen_rate_mg_g_toc_ma[valid], color="#2a9d8f", alpha=0.28, label="生油速率")
        ax_r.plot(ages, trc.oil_gen_rate_mg_g_toc_ma[valid], color="#0f766e", lw=1.6)
        ax_r.plot(ages, trc.gas_gen_rate_mg_g_toc_ma[valid], color="#dc2626", lw=1.6, ls="--", label="生气速率")
        ax_r.legend(fontsize=7.8, loc="upper left")
    else:
        ax_r.fill_between(ages, 0.0, trc.gen_rate_mg_g_toc_ma[valid], color="#fcbf49", alpha=0.35, label="生烃速率")
    ax_r.set_ylabel("生油/生气速率 (mg HC/g TOC/Ma)", color="#0f766e", fontsize=9)

    ax = axes[1, 1]
    ax.plot(ages, trc.gen_mg_g_toc[valid], color="#003049", lw=2.2, label="累计总生烃")
    if len(trc.oil_gen_mg_g_toc) == len(trc.ages_ma):
        ax.plot(ages, trc.oil_gen_mg_g_toc[valid], color="#0f766e", lw=1.8, label="累计生油量")
        ax.plot(ages, trc.gas_gen_mg_g_toc[valid], color="#dc2626", lw=1.8, ls="-.", label="累计生气量")
    ax.plot(ages, trc.expelled_mg_g_toc[valid], color="#d97706", lw=1.7, ls="--", label="累计排烃量")
    ax.set_ylabel("生/排烃量 (mg HC/g TOC)", fontsize=9.5)
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=10)
    ax.set_title(f"{source_fm} 累计生油/生气与排烃演化", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax.legend(fontsize=8.0)

    axes[0, 0].invert_xaxis()
    return fig


def plot_source_rock_kinetics(
    result: BasinSimulationResult,
    source_fm: str,
    out_path: Path,
    kinetic_label: str = "Burnham '89 Type II",
    dpi: int = 300,
) -> None:
    fig = build_source_rock_kinetics_figure(result, source_fm, kinetic_label=kinetic_label, dpi=dpi)
    _save_figure(fig, out_path, dpi=dpi)


def _overlay_paleo_pressure_points(
    ax,
    result: BasinSimulationResult,
    formations: Sequence[str] | set[str],
    y_mode: str = "dp",
) -> list[Any]:
    """Overlay fluid-inclusion / tectonic expulsion diagnostic markers on a time-series pressure axis.

    y_mode: 'dp' (excess overpressure MPa), 'pp' (total pore pressure MPa), or 'pc' (pressure coeff).
    """
    diags = getattr(result, "paleo_pressure_diagnostics", None) or []
    if not diags:
        return []
    fm_set = set(formations)
    buckets: dict[str, tuple[list[float], list[float]]] = {
        "triggered": ([], []),
        "not_reached": ([], []),
        "calibration": ([], []),
    }
    windows: list[tuple[float, float, float, str]] = []
    for rec in diags:
        if rec.get("formation") not in fm_set:
            continue
        status = str(rec.get("status") or "")
        if status not in buckets:
            continue
        age = rec.get("age_ma")
        t_dp = rec.get("target_dp_mpa")
        t_pp = rec.get("target_pp_mpa")
        ph = rec.get("hydrostatic_mpa")
        if age is None or t_dp is None or t_pp is None:
            continue
        if y_mode == "pp":
            y_val = float(t_pp)
        elif y_mode == "pc":
            if ph is None or float(ph) <= 0.01:
                continue
            y_val = float(t_pp) / float(ph)
        else:
            y_val = float(t_dp)
        buckets[status][0].append(float(age))
        buckets[status][1].append(y_val)
        if rec.get("end_age_ma") is not None:
            windows.append((float(age), float(rec["end_age_ma"]), y_val, status))

    handles: list[Any] = []
    styles = (
        ("triggered", "v", "#BE123C", "#0F172A", 68, "已触发构造泄压点"),
        ("not_reached", "X", "#D97706", "#0F172A", 72, "未达标告警点（计算偏低）"),
        ("calibration", "D", "#1D4ED8", "#FFFFFF", 56, "古压力标定参考点"),
    )
    for key, marker, fc, ec, sz, lbl in styles:
        xs, ys = buckets[key]
        if xs:
            sc = ax.scatter(xs, ys, marker=marker, s=sz, color=fc, edgecolor=ec, linewidth=0.9, zorder=7, label=lbl)
            handles.append(sc)
    for a0, a1, yv, status in windows:
        col = "#BE123C" if status == "triggered" else "#D97706"
        ax.plot([a0, a1], [yv, yv], color=col, lw=2.4, ls="-", alpha=0.85, zorder=6)
    return handles


def build_overpressure_history_figure(
    result: BasinSimulationResult,
    target_fms: Sequence[str],
    dpi: int = 120,
) -> Figure:
    """Build Figure 4: Excess pore pressure evolution contour + compaction vs HC overpressure curves."""
    _configure_fonts()
    fig = Figure(figsize=(13.5, 6.0), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})
    for a in axes:
        _style_axis(a)

    ax = axes[0]
    max_depth = max(float(np.nanmax(result.present_depth_m)) * 1.04, 100.0)
    z_grid = np.linspace(0.0, max_depth, 240)
    op_grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, result.snapshot_op_total_mpa, z_grid)

    vmax = max(float(np.nanmax(op_grid)) if np.isfinite(op_grid).any() else 2.0, 2.0)
    levels = np.linspace(0.0, vmax, 16)
    if np.isfinite(op_grid).any():
        cf = ax.contourf(result.ages_ma, z_grid, op_grid, levels=levels, cmap="YlOrRd", alpha=0.88)
        cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=1.0)
        cbar.set_label("剩余孔隙压力 / 超压 (MPa)", fontsize=12.5)

    for idx, fm_name in enumerate(result.formation_names):
        trc = result.horizon_traces[fm_name]
        ax.plot(trc.ages_ma, trc.depth_top_m, color="#1d3557", lw=1.15)
        if idx == len(result.formation_names) - 1:
            ax.plot(trc.ages_ma, trc.depth_base_m, color="#1d3557", lw=1.35)
        mid_0 = trc.depth_mid_m[-1]
        if np.isfinite(mid_0):
            txt = ax.text(-0.5, mid_0, fm_name, va="center", ha="left", fontsize=10.5, color="#0F172A")
            txt._basin_text_role = "formation"

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlim(float(result.ages_ma[0]) + 1.0, -5.2)
    ax.set_ylim(max_depth, 0.0)
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=10)
    ax.set_ylabel("埋深 TVD (m)", fontsize=10)
    ax.set_title("1D 古超压演化历史（欠压实 + 生烃增压）", fontsize=11.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")

    ax = axes[1]
    colors = ["#d62828", "#2a9d8f", "#264653", "#f77f00", "#7209b7"]
    plotted = 0
    for i, fm in enumerate(target_fms):
        if fm not in result.horizon_traces:
            continue
        trc = result.horizon_traces[fm]
        valid = np.isfinite(trc.overpressure_total_mpa)
        if not np.any(valid):
            continue
        c = colors[i % len(colors)]
        ax.plot(trc.ages_ma[valid], trc.overpressure_total_mpa[valid], color=c, lw=2.1, label=f"{fm} 总超压")
        ax.plot(trc.ages_ma[valid], trc.overpressure_comp_mpa[valid], color=c, lw=1.4, ls="--", label=f"{fm} 纯欠压实")
        if len(trc.overpressure_guo_mpa) == len(trc.ages_ma) and np.nanmax(np.where(valid, trc.overpressure_guo_mpa, 0.0)) > 0.05:
            ax.plot(trc.ages_ma[valid], trc.overpressure_guo_mpa[valid], color=c, lw=1.8, ls="-.", label=f"{fm} 郭小文生烃增压")
            if (
                len(trc.overpressure_guo_unconstrained_mpa) == len(trc.ages_ma)
                and np.nanmax(np.abs(np.where(valid, trc.overpressure_guo_unconstrained_mpa - trc.overpressure_guo_mpa, 0.0))) > 0.05
            ):
                ax.plot(
                    trc.ages_ma[valid],
                    trc.overpressure_guo_unconstrained_mpa[valid],
                    color=c,
                    lw=1.2,
                    ls=":",
                    alpha=0.85,
                    label=f"{fm} 郭模型(无构造对照)",
                )
        plotted += 1

    _overlay_paleo_pressure_points(ax, result, target_fms, y_mode="dp")

    ax.invert_xaxis()
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=10)
    ax.set_ylabel("剩余孔隙压力 / 超压 (MPa)", fontsize=10)
    ax.set_title("目标层段古超压成因分解", fontsize=11.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    if plotted:
        ax.legend(fontsize=8.2, loc="upper left")

    return fig


def plot_overpressure_history(
    result: BasinSimulationResult,
    target_fms: Sequence[str],
    out_path: Path,
    dpi: int = 300,
) -> None:
    fig = build_overpressure_history_figure(result, target_fms, dpi=dpi)
    _save_figure(fig, out_path, dpi=dpi)


def build_dashboard_2x2_figure(
    result: BasinSimulationResult,
    obs_ro_tvd: np.ndarray | Sequence[float] | None,
    obs_ro_val: np.ndarray | Sequence[float] | None,
    source_fm: str,
    target_fms: Sequence[str],
    result_no_sekiguchi: BasinSimulationResult | None = None,
    dpi: int = 110,
) -> Figure:
    """Build an executive 2x2 overview dashboard combining burial, Ro calibration, kinetics, and overpressure."""
    _configure_fonts()
    fig = Figure(figsize=(13.5, 8.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(2, 2)

    # Top-left: Burial + Easy%Ro
    _draw_burial_on_axis(fig, axes[0, 0], result, compact=True)

    # Top-right: Ro Calibration + Temp
    ax = axes[0, 1]
    _style_axis(ax)
    obs_z = np.asarray(obs_ro_tvd if obs_ro_tvd is not None else [], dtype=float)
    obs_r = np.asarray(obs_ro_val if obs_ro_val is not None else [], dtype=float)
    max_depth = max(float(np.nanmax(result.present_depth_m)) * 1.03, 100.0)
    ax.plot(result.present_ro, result.present_depth_m, color="#2a9d8f", lw=2.0, label="模拟 Easy%Ro")
    if result_no_sekiguchi is not None:
        ax.plot(result_no_sekiguchi.present_ro, result_no_sekiguchi.present_depth_m, color="#457b9d", lw=1.3, ls="--", label="无校正对照")
    if len(obs_z) > 0 and len(obs_z) == len(obs_r):
        ax.scatter(obs_r, obs_z, color="#e63946", edgecolor="#0F172A", s=34, zorder=5, label=f"实测 Ro ({len(obs_z)}点)")
    ax.set_ylim(max_depth, 0.0)
    ax.set_xlabel("Easy%Ro (%)", fontsize=9, color="#2a9d8f")
    ax.set_ylabel("垂深 TVD (m)", fontsize=9)
    ax.set_title("现今地温与 Ro 标定拟合", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
    ax.legend(fontsize=7.6, loc="lower left")
    ax_t = ax.twiny()
    ax_t.plot(result.present_temp_c, result.present_depth_m, color="#d62828", lw=1.5, ls="-.", alpha=0.85)
    ax_t.set_xlabel("温度 (°C)", fontsize=8.5, color="#d62828")
    ax_t.tick_params(labelsize=7.8, colors="#b91c1c")

    # Bottom-left: Source Rock TR & Generation
    ax = axes[1, 0]
    _style_axis(ax)
    src_name = source_fm if source_fm in result.horizon_traces else result.formation_names[-1]
    trc = result.horizon_traces[src_name]
    valid = np.isfinite(trc.depth_mid_m)
    ages = trc.ages_ma[valid]
    ax.plot(ages, trc.tr_mid[valid] * 100.0, color="#f77f00", lw=2.0, label="转化率 TR (%)")
    ax.set_ylabel("转化率 TR (%)", fontsize=9, color="#d97706")
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=9)
    ax.set_title(f"{src_name} 生烃转化率与累计生烃", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
    ax.invert_xaxis()
    ax_g = ax.twinx()
    ax_g.plot(ages, trc.gen_mg_g_toc[valid], color="#003049", lw=1.7, ls="--", label="累计生烃")
    ax_g.plot(ages, trc.expelled_mg_g_toc[valid], color="#d62828", lw=1.4, ls=":", label="累计排烃")
    ax_g.set_ylabel("生/排烃 (mg/g TOC)", fontsize=8.5, color="#003049")
    ax_g.tick_params(labelsize=7.8)

    # Bottom-right: Overpressure Decomposition
    ax = axes[1, 1]
    _style_axis(ax)
    colors = ["#d62828", "#2a9d8f", "#264653", "#f77f00"]
    plotted = 0
    for i, fm in enumerate(target_fms):
        if fm not in result.horizon_traces:
            continue
        t_fm = result.horizon_traces[fm]
        v = np.isfinite(t_fm.overpressure_total_mpa)
        if not np.any(v):
            continue
        c = colors[i % len(colors)]
        ax.plot(t_fm.ages_ma[v], t_fm.overpressure_total_mpa[v], color=c, lw=1.9, label=f"{fm} 总超压")
        ax.plot(t_fm.ages_ma[v], t_fm.overpressure_comp_mpa[v], color=c, lw=1.2, ls="--", label=f"{fm} 欠压实")
        if len(t_fm.overpressure_guo_mpa) == len(t_fm.ages_ma) and np.nanmax(np.where(v, t_fm.overpressure_guo_mpa, 0.0)) > 0.05:
            ax.plot(t_fm.ages_ma[v], t_fm.overpressure_guo_mpa[v], color=c, lw=1.5, ls="-.", label=f"{fm} 郭小文生烃")
            if (
                len(t_fm.overpressure_guo_unconstrained_mpa) == len(t_fm.ages_ma)
                and np.nanmax(np.abs(np.where(v, t_fm.overpressure_guo_unconstrained_mpa - t_fm.overpressure_guo_mpa, 0.0))) > 0.05
            ):
                ax.plot(t_fm.ages_ma[v], t_fm.overpressure_guo_unconstrained_mpa[v], color=c, lw=1.0, ls=":", alpha=0.8, label=f"{fm} 郭(无构造)")
        plotted += 1
    _overlay_paleo_pressure_points(ax, result, target_fms, y_mode="dp")
    ax.invert_xaxis()
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=9)
    ax.set_ylabel("古超压 (MPa)", fontsize=9)
    ax.set_title("目标层段古超压演化分解", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
    if plotted:
        ax.legend(fontsize=7.4, loc="upper left", ncol=2)

    return fig


def build_strat_column_figure(
    events: Sequence[Mapping[str, Any]],
    source_formations: set[str] | Sequence[str] = (),
    selected_name: str | None = None,
    dpi: int = 105,
) -> Figure:
    """Build a live BasinMod-style 1D stratigraphic & lithology column preview."""
    _configure_fonts()
    fig = Figure(figsize=(4.2, 6.4), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _style_axis(ax)
    src_set = set(source_formations)

    formations = [e for e in events if str(e.get("event_type", "F")).upper() == "F"]
    if not formations:
        ax.text(0.5, 0.5, "暂无沉积层位\n请添加或导入 Excel", ha="center", va="center", fontsize=10, color="#64748B")
        ax.set_axis_off()
        return fig

    # Track erosion events occurring right above each formation
    erosion_above: dict[str, list[tuple[str, float]]] = {}
    pending_erosions: list[tuple[str, float]] = []
    for ev in events:
        etype = str(ev.get("event_type", "F")).upper()
        if etype == "E":
            erod = abs(float(ev.get("eroded_thick_m") or 0.0))
            pending_erosions.append((str(ev.get("name", "E")), erod))
        elif etype == "F":
            if pending_erosions:
                erosion_above[str(ev.get("name", ""))] = list(pending_erosions)
                pending_erosions.clear()

    max_z = 0.0
    used_liths: set[str] = set()
    cursor_z = 0.0
    for ev in formations:
        name = str(ev.get("name", ""))
        top_raw = ev.get("top_depth_m")
        thick = max(float(ev.get("present_thick_m") or 0.0), 1.0)
        z_top = float(top_raw) if top_raw is not None else cursor_z
        z_bot = z_top + thick
        cursor_z = z_bot
        max_z = max(max_z, z_bot)

        mix = ev.get("lithology_mix") or {}
        pos_items = [(k, float(v)) for k, v in mix.items() if k in LITHOLOGY_COLORS and float(v) > 0.0]
        total = sum(v for _, v in pos_items) or 1.0
        x_left = 0.0
        for lith, val in pos_items:
            w = val / total
            used_liths.add(lith)
            rect = Rectangle(
                (x_left, z_top),
                w,
                thick,
                facecolor=LITHOLOGY_COLORS[lith],
                edgecolor="none",
                alpha=0.92,
            )
            ax.add_patch(rect)
            x_left += w

        # Formation outer border (highlight selected formation)
        is_sel = selected_name is not None and name == selected_name
        border = Rectangle(
            (0.0, z_top),
            1.0,
            thick,
            facecolor="none",
            edgecolor="#1D4ED8" if is_sel else "#334155",
            linewidth=2.2 if is_sel else 0.75,
            zorder=4 if is_sel else 2,
        )
        ax.add_patch(border)

        # Formation label on right side
        z_mid = 0.5 * (z_top + z_bot)
        age_str = f"{float(ev.get('begin_age_ma') or 0.0):g} Ma"
        tag = f" ★" if name in src_set else ""
        ax.text(
            1.04,
            z_mid,
            f"{name}{tag} ({age_str})",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if (is_sel or name in src_set) else "normal",
            color="#B91C1C" if name in src_set else ("#1D4ED8" if is_sel else "#1E293B"),
        )

        # Wavy red unconformity line if erosion occurred right above this formation
        if name in erosion_above:
            xs = np.linspace(0.0, 1.0, 40)
            amp = max(max_z * 0.004, 8.0)
            ys = z_top + amp * np.sin(xs * 8.0 * np.pi)
            ax.plot(xs, ys, color="#DC2626", lw=1.4, zorder=5)
            erod_txt = ", ".join(f"{en}(-{et:g}m)" for en, et in erosion_above[name])
            ax.text(0.5, z_top - amp * 1.1, erod_txt, ha="center", va="bottom", fontsize=6.8, color="#DC2626", fontweight="bold")

    ax.set_xlim(0.0, 2.08)
    ax.set_ylim(max(max_z * 1.04, 100.0), -max(max_z * 0.02, 20.0))
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_ylabel("现今垂深 TVD (m)", fontsize=9)
    ax.set_title("1D 地层与岩性柱状预览", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    if used_liths:
        handles = [
            Patch(facecolor=LITHOLOGY_COLORS[k], edgecolor="#475569", linewidth=0.5, label=LITHOLOGY_CN_NAMES[k])
            for k in LITHOLOGY_ORDER
            if k in used_liths
        ]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, -0.18), ncol=3, fontsize=7.2, frameon=False)
    return fig


def build_heat_flow_preview_figure(
    hf_rows: Sequence[Mapping[str, Any]],
    swit_c: float = 15.0,
    dpi: int = 105,
) -> Figure:
    """Build a live basal heat flow history preview curve."""
    _configure_fonts()
    fig = Figure(figsize=(5.6, 4.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    pts = sorted(
        [(float(r["age_ma"]), float(r["heat_flow_mw_m2"])) for r in hf_rows if r.get("age_ma") is not None and r.get("heat_flow_mw_m2") is not None],
        key=lambda item: item[0],
    )
    if not pts:
        ax.text(0.5, 0.5, "暂无热流控制点", ha="center", va="center", color="#64748B")
        ax.set_axis_off()
        return fig

    ages = np.array([p[0] for p in pts], dtype=float)
    hfs = np.array([p[1] for p in pts], dtype=float)
    ax.plot(ages, hfs, color="#D62828", lw=2.1, marker="o", markersize=4.8, markerfacecolor="#FFFFFF", markeredgewidth=1.4)
    ax.fill_between(ages, np.min(hfs) * 0.9, hfs, color="#FCA5A5", alpha=0.22)
    ax.invert_xaxis()
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=9.5)
    ax.set_ylabel("基底热流 (mW/m²)", fontsize=9.5)
    ax.set_title(f"基底热流演化史（SWIT = {swit_c:.1f} °C）", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    return fig


def build_ro_preview_figure(ro_rows: Sequence[Mapping[str, Any]], dpi: int = 105) -> Figure:
    """Build a live measured Ro vs TVD scatter preview."""
    _configure_fonts()
    fig = Figure(figsize=(5.0, 4.5), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    pts = [(float(r["tvd_m"]), float(r["ro"])) for r in ro_rows if r.get("tvd_m") is not None and r.get("ro") is not None]
    if not pts:
        ax.text(0.5, 0.5, "暂无实测 Ro 数据\n可在左侧表格添加或导入 Excel", ha="center", va="center", color="#64748B")
        ax.set_axis_off()
        return fig

    zs = np.array([p[0] for p in pts], dtype=float)
    rs = np.array([p[1] for p in pts], dtype=float)
    ax.scatter(rs, zs, color="#E63946", edgecolor="#0F172A", s=45, zorder=4)
    ax.invert_yaxis()
    ax.set_xlabel("实测镜质体反射率 Ro (%)", fontsize=9.5)
    ax.set_ylabel("垂深 TVD (m)", fontsize=9.5)
    ax.set_title(f"实测 Ro 深度分布（共 {len(pts)} 点）", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    return fig


def build_conductivity_preview_figure(
    lith_library: Mapping[str, LithologyProps] = BASINMOD_LITHOLOGIES,
    constants: FluidRockConstants | None = None,
    dpi: int = 105,
) -> Figure:
    """Plot Sekiguchi (1984) matrix k(T) and Deming & Chapman water k_w(T) curves."""
    _configure_fonts()
    c = constants or FluidRockConstants()
    fig = Figure(figsize=(6.4, 4.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    temps = np.linspace(0.0, 250.0, 120)
    for name in ("Evaporite", "Dolomite", "Sandstone", "Limestone", "Siltstone", "Shale", "Kerogen"):
        if name not in lith_library:
            continue
        k20 = lith_library[name].k_matrix_20
        kt = sekiguchi_matrix_conductivity(k20, temps, t0_k=c.sekiguchi_t0_k, tm_k=c.sekiguchi_tm_k, k_m=c.sekiguchi_km)
        ax.plot(temps, kt, lw=1.8, color=LITHOLOGY_COLORS[name], label=f"{LITHOLOGY_CN_NAMES[name]} ({k20:g})")

    kw = water_thermal_conductivity(temps)
    ax.plot(temps, kw, lw=1.7, ls="--", color="#0284C7", label="孔隙水 (Deming & Chapman)")
    ax.axvline(20.0, color="#94A3B8", lw=0.8, ls=":")
    ax.set_xlabel("温度 T (°C)", fontsize=9.5)
    ax.set_ylabel("热导率 k(T) [W/(m·K)]", fontsize=9.5)
    ax.set_title("Sekiguchi (1984) 骨架与孔隙水热导率随温度变化", fontsize=10.5, fontweight="bold", color="#1E3A5F")
    ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")
    return fig


# ---------------------------------------------------------------------------
# BasinMod 1-D Interactive Graph Builders (StdBhist / X vs. Time / X vs. Depth)
# ---------------------------------------------------------------------------

BURIAL_CONTOUR_FIELDS: tuple[tuple[str, str], ...] = (
    ("none", "无云图填充"),
    ("ro", "成熟度 Easy%Ro (%)"),
    ("temp", "地层温度 (°C)"),
    ("op_total", "总古超压 (MPa)"),
    ("op_comp", "纯欠压实超压 (MPa)"),
    ("op_guo", "生烃超压 · 郭小文模型 (MPa)"),
    ("pc", "压力系数"),
    ("pc_guo", "生烃压力系数 · 郭小文模型"),
    ("phi", "孔隙度 (%)"),
)

X_VS_TIME_VARS: tuple[tuple[str, str, str], ...] = (
    ("oil_gen_rate", "生油速率 Oil Gen Rate / TOC", "mg HC/g TOC/Ma"),
    ("gas_gen_rate", "生气速率 Gas Gen Rate / TOC", "mg HC/g TOC/Ma"),
    ("ro", "成熟度 Easy%Ro", "%"),
    ("temp_c", "地层温度 Temperature", "°C"),
    ("tr_pct", "干酪根转化率 TR", "%"),
    ("oil_gen_cum", "累计生油量 Cumulative Oil", "mg HC/g TOC"),
    ("gas_gen_cum", "累计生气量 Cumulative Gas", "mg HC/g TOC"),
    ("oil_expel_cum", "累计排油量 Expelled Oil", "mg HC/g TOC"),
    ("gas_expel_cum", "累计排气量 Expelled Gas", "mg HC/g TOC"),
    ("gen_rate", "总生烃速率 Total Gen Rate", "mg HC/g TOC/Ma"),
    ("gen_cum", "累计总生烃 Cumulative Gen", "mg HC/g TOC"),
    ("expel_cum", "累计总排烃 Cumulative Expel", "mg HC/g TOC"),
    ("op_total", "总古超压 Overpressure Total", "MPa"),
    ("op_comp", "纯欠压实超压 Overpressure Comp", "MPa"),
    ("op_hc", "生烃增压增量 HC Increment", "MPa"),
    ("op_guo", "生烃超压 (郭小文模型) Guo HC Overpressure", "MPa"),
    ("op_guo_unc", "生烃超压 (郭模型无构造对照) Guo Unconstrained", "MPa"),
    ("pp", "孔隙压力 Pore Pressure", "MPa"),
    ("pp_guo", "生烃孔隙压力 (郭小文模型) Guo Pore Pressure", "MPa"),
    ("pp_guo_unc", "生烃孔隙压力 (郭模型无构造对照) Guo Pp Unconstrained", "MPa"),
    ("hydro", "静水压力 Hydrostatic", "MPa"),
    ("litho", "上覆岩层压力 Lithostatic", "MPa"),
    ("pc", "压力系数 Pressure Coeff", "无量纲"),
    ("pc_guo", "生烃压力系数 (郭小文模型) Guo Pressure Coeff", "无量纲"),
    ("pc_guo_unc", "生烃压力系数 (郭模型无构造对照) Guo PC Unconstrained", "无量纲"),
    ("depth", "埋深 Depth TVD", "m"),
)

X_VS_DEPTH_VARS: tuple[tuple[str, str, str], ...] = (
    ("temp_c", "地层温度 Temperature", "°C"),
    ("ro", "成熟度 Easy%Ro", "%"),
    ("phi_pct", "孔隙度 Porosity", "%"),
    ("k_bulk", "体热导率 Thermal Cond.", "W/(m·K)"),
    ("op_total", "总古超压 Overpressure Total", "MPa"),
    ("op_comp", "纯欠压实超压 Overpressure Comp", "MPa"),
    ("op_guo", "生烃超压 (郭小文模型) Guo HC Overpressure", "MPa"),
    ("op_guo_unc", "生烃超压 (郭模型无构造对照) Guo Unconstrained", "MPa"),
    ("pp", "孔隙压力 Pore Pressure", "MPa"),
    ("pp_guo", "生烃孔隙压力 (郭小文模型) Guo Pore Pressure", "MPa"),
    ("pp_guo_unc", "生烃孔隙压力 (郭模型无构造对照) Guo Pp Unconstrained", "MPa"),
    ("hydro", "静水压力 Hydrostatic", "MPa"),
    ("litho", "上覆岩层压力 Lithostatic", "MPa"),
    ("pc", "压力系数 Pressure Coeff", "无量纲"),
    ("pc_guo", "生烃压力系数 (郭小文模型) Guo Pressure Coeff", "无量纲"),
    ("pc_guo_unc", "生烃压力系数 (郭模型无构造对照) Guo PC Unconstrained", "无量纲"),
)


def build_custom_burial_figure(
    result: BasinSimulationResult,
    options: Mapping[str, Any] | None = None,
    *,
    events: Sequence[Mapping[str, Any]] | None = None,
    dpi: int = 115,
) -> Figure:
    """Build BasinMod-style configurable Burial History figure (Image 3 setup)."""
    _configure_fonts()
    opts = dict(options or {})
    show_burial = bool(opts.get("show_burial_curve", True))
    show_isotherms = bool(opts.get("show_isotherms", True))
    iso_interval = max(float(opts.get("isotherm_interval_c", 20.0)), 2.0)
    show_vr_win = bool(opts.get("show_maturity_windows", True))
    contour_field = str(opts.get("contour_field", "ro" if show_vr_win else "none"))
    shade_lith = bool(opts.get("shade_lithology", False))
    selected_fms = list(opts.get("selected_formations") or result.formation_names)
    selected_fms = [fm for fm in result.formation_names if fm in selected_fms] or list(result.formation_names)

    fig = Figure(figsize=(11.2, 6.6), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    _style_axis(ax)

    max_depth = max(float(np.nanmax(result.present_depth_m)) * 1.04, 100.0)
    z_grid = np.linspace(0.0, max_depth, 400)
    dz_eps = 0.55 * (z_grid[1] - z_grid[0])

    # Build mask restricting contours, maturity fills, and isotherms strictly to selected formations
    is_subset = len(selected_fms) < len(result.formation_names)
    selected_mask = np.zeros((len(z_grid), len(result.ages_ma)), dtype=bool)
    for fm_name in selected_fms:
        trc = result.horizon_traces[fm_name]
        z_t = trc.depth_top_m[None, :]
        z_b = trc.depth_base_m[None, :]
        valid_col = np.isfinite(z_t) & np.isfinite(z_b) & (z_b >= z_t)
        inside = valid_col & (z_grid[:, None] >= z_t - dz_eps) & (z_grid[:, None] <= z_b + dz_eps)
        selected_mask |= inside

    # 1. Optional lithology shading between formation top and base
    if shade_lith and events:
        mix_map = {str(e.get("name", "")): (e.get("lithology_mix") or {}) for e in events if str(e.get("event_type", "F")).upper() == "F"}
        for fm_name in selected_fms:
            trc = result.horizon_traces[fm_name]
            valid = np.isfinite(trc.depth_top_m) & np.isfinite(trc.depth_base_m)
            if not np.any(valid):
                continue
            mix = mix_map.get(fm_name, {})
            dom = max(mix.items(), key=lambda kv: float(kv[1]))[0] if mix else "Shale"
            color = LITHOLOGY_COLORS.get(dom, "#94A3B8")
            ax.fill_between(trc.ages_ma[valid], trc.depth_top_m[valid], trc.depth_base_m[valid], color=color, alpha=0.42, zorder=1)

    # 2. Optional contour / maturity window fill (masked to selected formations; unified palette)
    if contour_field == "ro" or (contour_field == "none" and show_vr_win):
        ro_grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, result.snapshot_ro, z_grid)
        if is_subset:
            ro_grid = np.where(selected_mask, ro_grid, np.nan)
        norm = BoundaryNorm(MATURITY_RO_LEVELS, len(MATURITY_RO_COLORS))
        if np.isfinite(ro_grid).any():
            cf = ax.contourf(
                result.ages_ma,
                z_grid,
                ro_grid,
                levels=MATURITY_RO_LEVELS,
                colors=MATURITY_RO_COLORS,
                norm=norm,
                alpha=MATURITY_RO_ALPHA if not shade_lith else 0.45,
                zorder=2,
            )
            cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=1.0)
            cbar.set_label("Easy%Ro (%)", fontsize=12.5)
            cbar.set_ticks(MATURITY_RO_TICKS)
            cbar.set_ticklabels(MATURITY_RO_TICK_LABELS)
            cbar.ax.tick_params(labelsize=11.5)
    elif contour_field != "none":
        field_map = {
            "temp": (result.snapshot_temps_c, "温度 (°C)", "RdYlBu_r", 1.0),
            "op_total": (result.snapshot_op_total_mpa, "总古超压 (MPa)", "YlOrRd", 1.0),
            "op_comp": (result.snapshot_op_comp_mpa, "纯欠压实超压 (MPa)", "YlOrRd", 1.0),
            "op_guo": (result.snapshot_op_guo_mpa, "生烃超压 · 郭小文模型 (MPa)", "YlOrRd", 1.0),
            "pc": (result.snapshot_pc, "压力系数", "plasma", 1.0),
            "pc_guo": (result.snapshot_pc_guo, "生烃压力系数 · 郭小文模型", "plasma", 1.0),
            "phi": (result.snapshot_phi, "孔隙度 (%)", "YlGnBu", 100.0),
        }
        if contour_field in field_map:
            snaps, label, cmap, scale = field_map[contour_field]
            grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, snaps, z_grid) * scale
            if is_subset:
                grid = np.where(selected_mask, grid, np.nan)
            if np.isfinite(grid).any():
                vmin = float(np.nanmin(grid))
                vmax = max(float(np.nanmax(grid)), vmin + 1e-3)
                levels = np.linspace(vmin, vmax, 16)
                cf = ax.contourf(result.ages_ma, z_grid, grid, levels=levels, cmap=cmap, alpha=0.85 if not shade_lith else 0.48, zorder=2)
                cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=1.0)
                cbar.set_label(label, fontsize=12.5)

    # 3. Isotherms (masked to selected formations)
    if show_isotherms:
        temp_grid = _build_regular_field(result.ages_ma, result.snapshot_depths_m, result.snapshot_temps_c, z_grid)
        if is_subset:
            temp_grid = np.where(selected_mask, temp_grid, np.nan)
        if np.isfinite(temp_grid).any():
            tmin = float(np.nanmin(temp_grid))
            tmax = float(np.nanmax(temp_grid))
            start_lv = np.ceil(max(tmin, 20.0) / iso_interval) * iso_interval
            levels = np.arange(start_lv, tmax, iso_interval)
            if len(levels) > 0:
                cs = ax.contour(result.ages_ma, z_grid, temp_grid, levels=levels, colors="#c1121f", linewidths=1.0, linestyles="--", zorder=3)
                for t in ax.clabel(cs, inline=True, fontsize=10.5, fmt="%g°C") or ():
                    t._basin_text_role = "contour"

    # 4. Burial history curves (top + bottom boundaries for every selected formation)
    if show_burial:
        selected_set = set(selected_fms)
        fm_index = {name: i for i, name in enumerate(result.formation_names)}
        for fm_name in selected_fms:
            trc = result.horizon_traces[fm_name]
            ax.plot(trc.ages_ma, trc.depth_top_m, color="#1d3557", linewidth=1.4, zorder=4)
            pos_i = fm_index[fm_name]
            next_selected = (pos_i + 1 < len(result.formation_names)) and (result.formation_names[pos_i + 1] in selected_set)
            if not next_selected:
                ax.plot(trc.ages_ma, trc.depth_base_m, color="#1d3557", linewidth=1.6, zorder=4)
            mid_0 = trc.depth_mid_m[-1]
            if np.isfinite(mid_0):
                txt = ax.text(-0.6, mid_0, fm_name, va="center", ha="left", fontsize=11.5, color="#0F172A", zorder=5)
                txt._basin_text_role = "formation"

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlim(float(result.ages_ma[0]) + 1.0, -5.6)
    ax.set_ylim(max_depth, 0.0)
    ax.set_xlabel("地质年代 Age (Ma)", fontsize=13.5)
    ax.set_ylabel("埋深 TVD (m)", fontsize=13.5)
    title_suffix = dict(BURIAL_CONTOUR_FIELDS).get(contour_field, "")
    title = f"1D 埋藏史图（{title_suffix}）" if contour_field != "none" else "1D 埋藏史图"
    ax.set_title(title, fontsize=15.0, fontweight="bold", color="#1E3A5F")
    ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    return fig


def _resolve_present_depth_trajectory(
    result: BasinSimulationResult,
    z_present_m: float,
) -> tuple[str | None, np.ndarray]:
    """Trace a rock parcel at present-day depth z_present_m backward through its true burial trajectory."""
    n = len(result.ages_ma)
    z_target = max(float(z_present_m), 0.0)
    matched_fm: str | None = None
    frac = 0.5
    best_dist = float("inf")
    for fm_name in result.formation_names:
        trc = result.horizon_traces.get(fm_name)
        if trc is None or len(trc.depth_top_m) == 0:
            continue
        z0 = float(trc.depth_top_m[-1])
        z1 = float(trc.depth_base_m[-1])
        if not (np.isfinite(z0) and np.isfinite(z1)):
            continue
        if z0 - 1e-6 <= z_target <= z1 + 1e-6:
            matched_fm = fm_name
            frac = float(np.clip((z_target - z0) / max(z1 - z0, 1e-6), 0.0, 1.0))
            break
        dist = min(abs(z_target - z0), abs(z_target - z1))
        if dist < best_dist:
            best_dist = dist
            matched_fm = fm_name
            frac = 0.0 if z_target < z0 else 1.0

    if matched_fm is None:
        return None, np.full(n, z_target, dtype=float)
    trc = result.horizon_traces[matched_fm]
    z_traj = trc.depth_top_m + frac * (trc.depth_base_m - trc.depth_top_m)
    return matched_fm, z_traj


def _extract_time_series(
    result: BasinSimulationResult,
    formation: str,
    position: str,
    specified_depth_m: float | None,
    var_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    ages = result.ages_ma
    if formation == "__SPECIFIED_DEPTH__":
        z_present = float(specified_depth_m or 2000.0)
        matched_fm, z_traj = _resolve_present_depth_trajectory(result, z_present)
        n = len(ages)
        vals = np.full(n, np.nan, dtype=float)
        snaps_op_guo_unc = (
            result.snapshot_op_guo_unconstrained_mpa
            if len(result.snapshot_op_guo_unconstrained_mpa) == n
            else result.snapshot_op_guo_mpa
        )
        snaps_pp_guo_unc = (
            result.snapshot_pp_guo_unconstrained_mpa
            if len(result.snapshot_pp_guo_unconstrained_mpa) == n
            else result.snapshot_pp_guo_mpa
        )
        snaps_pc_guo_unc = (
            result.snapshot_pc_guo_unconstrained
            if len(result.snapshot_pc_guo_unconstrained) == n
            else result.snapshot_pc_guo
        )
        snap_map = {
            "temp_c": result.snapshot_temps_c,
            "ro": result.snapshot_ro,
            "op_total": result.snapshot_op_total_mpa,
            "op_comp": result.snapshot_op_comp_mpa,
            "op_guo": result.snapshot_op_guo_mpa,
            "op_guo_unc": snaps_op_guo_unc,
            "pp": result.snapshot_pp_mpa,
            "pp_guo": result.snapshot_pp_guo_mpa,
            "pp_guo_unc": snaps_pp_guo_unc,
            "pc": result.snapshot_pc,
            "pc_guo": result.snapshot_pc_guo,
            "pc_guo_unc": snaps_pc_guo_unc,
        }
        if var_key == "depth":
            return ages, z_traj
        if var_key == "hydro":
            for i in range(n):
                zi = z_traj[i]
                zc = result.snapshot_depths_m[i]
                if np.isfinite(zi) and len(zc) >= 2:
                    pp_i = np.interp(zi, zc, result.snapshot_pp_mpa[i])
                    op_i = np.interp(zi, zc, result.snapshot_op_total_mpa[i])
                    vals[i] = max(pp_i - op_i, 0.0)
            return ages, vals
        if var_key == "op_hc":
            for i in range(n):
                zi = z_traj[i]
                zc = result.snapshot_depths_m[i]
                if np.isfinite(zi) and len(zc) >= 2:
                    vals[i] = np.interp(zi, zc, result.snapshot_op_total_mpa[i] - result.snapshot_op_comp_mpa[i])
            return ages, vals
        if var_key in snap_map:
            snaps = snap_map[var_key]
            for i in range(n):
                zi = z_traj[i]
                zc = result.snapshot_depths_m[i]
                if np.isfinite(zi) and len(zc) >= 2 and i < len(snaps) and len(snaps[i]) == len(zc):
                    vals[i] = np.interp(zi, zc, snaps[i])
            return ages, vals
        # Fallback for formation-level kinetics/lithostatic traces using owning formation
        if matched_fm is not None and matched_fm in result.horizon_traces:
            return _extract_time_series(result, matched_fm, "middle", None, var_key)
        return ages, vals

    fm = formation if formation in result.horizon_traces else result.formation_names[-1]
    trc = result.horizon_traces[fm]
    if var_key == "depth":
        arr = trc.depth_top_m if position == "top" else (trc.depth_base_m if position == "bottom" else trc.depth_mid_m)
    elif var_key == "ro":
        arr = trc.ro_top if position == "top" else (trc.ro_base if position == "bottom" else trc.ro_mid)
    elif var_key == "temp_c":
        arr = trc.temp_mid_c
    elif var_key == "tr_pct":
        arr = trc.tr_mid * 100.0
    elif var_key == "gen_rate":
        arr = trc.gen_rate_mg_g_toc_ma
    elif var_key == "gen_cum":
        arr = trc.gen_mg_g_toc
    elif var_key == "expel_cum":
        arr = trc.expelled_mg_g_toc
    elif var_key == "oil_gen_rate":
        arr = trc.oil_gen_rate_mg_g_toc_ma if len(trc.oil_gen_rate_mg_g_toc_ma) == len(ages) else np.zeros_like(ages)
    elif var_key == "gas_gen_rate":
        arr = trc.gas_gen_rate_mg_g_toc_ma if len(trc.gas_gen_rate_mg_g_toc_ma) == len(ages) else np.zeros_like(ages)
    elif var_key == "oil_gen_cum":
        arr = trc.oil_gen_mg_g_toc if len(trc.oil_gen_mg_g_toc) == len(ages) else np.zeros_like(ages)
    elif var_key == "gas_gen_cum":
        arr = trc.gas_gen_mg_g_toc if len(trc.gas_gen_mg_g_toc) == len(ages) else np.zeros_like(ages)
    elif var_key == "oil_expel_cum":
        arr = trc.oil_expelled_mg_g_toc if len(trc.oil_expelled_mg_g_toc) == len(ages) else np.zeros_like(ages)
    elif var_key == "gas_expel_cum":
        arr = trc.gas_expelled_mg_g_toc if len(trc.gas_expelled_mg_g_toc) == len(ages) else np.zeros_like(ages)
    elif var_key == "op_total":
        arr = trc.overpressure_total_mpa
    elif var_key == "op_comp":
        arr = trc.overpressure_comp_mpa
    elif var_key == "op_hc":
        arr = trc.overpressure_total_mpa - trc.overpressure_comp_mpa
    elif var_key == "op_guo":
        arr = trc.overpressure_guo_mpa if len(trc.overpressure_guo_mpa) == len(ages) else np.zeros_like(ages)
    elif var_key == "op_guo_unc":
        arr = trc.overpressure_guo_unconstrained_mpa if len(trc.overpressure_guo_unconstrained_mpa) == len(ages) else trc.overpressure_guo_mpa
    elif var_key == "pp":
        arr = trc.pore_pressure_mpa
    elif var_key == "pp_guo":
        arr = trc.pore_pressure_guo_mpa if len(trc.pore_pressure_guo_mpa) == len(ages) else trc.hydrostatic_mpa
    elif var_key == "pp_guo_unc":
        arr = trc.pore_pressure_guo_unconstrained_mpa if len(trc.pore_pressure_guo_unconstrained_mpa) == len(ages) else trc.pore_pressure_guo_mpa
    elif var_key == "hydro":
        arr = trc.hydrostatic_mpa
    elif var_key == "litho":
        arr = trc.lithostatic_mpa
    elif var_key == "pc":
        arr = trc.pressure_coeff
    elif var_key == "pc_guo":
        arr = trc.pressure_coeff_guo if len(trc.pressure_coeff_guo) == len(ages) else np.ones_like(ages)
    elif var_key == "pc_guo_unc":
        arr = trc.pressure_coeff_guo_unconstrained if len(trc.pressure_coeff_guo_unconstrained) == len(ages) else trc.pressure_coeff_guo
    else:
        arr = np.full_like(ages, np.nan)
    return trc.ages_ma, arr


def _draw_horizontal_ro_windows(ax) -> None:
    """Draw unified horizontal colored Ro maturity bands matching Burial History palette & alpha."""
    y_lo, y_hi = ax.get_ylim()
    bands = (
        (0.2, 0.5, MATURITY_RO_COLORS[0]),
        (0.5, 0.7, MATURITY_RO_COLORS[1]),
        (0.7, 1.0, MATURITY_RO_COLORS[2]),
        (1.0, 1.3, MATURITY_RO_COLORS[3]),
        (1.3, 2.0, MATURITY_RO_COLORS[4]),
        (2.0, 10.0, MATURITY_RO_COLORS[5]),
    )
    for lo, hi, col in bands:
        ax.axhspan(lo, hi, color=col, alpha=MATURITY_RO_ALPHA, zorder=0)
    for lv in (0.5, 0.7, 1.0, 1.3, 2.0):
        ax.axhline(lv, color="#64748B", lw=0.65, ls=":", alpha=0.75, zorder=1)
    ax.set_ylim(y_lo, y_hi)


def _format_guo_status_note(result: BasinSimulationResult) -> str:
    """Format a concise Chinese note describing active Guo model branch and expulsion bounds."""
    meta = getattr(result, "guo_meta", None) or {}
    if not meta or not meta.get("enabled", True):
        return ""
    kinds = list(meta.get("used_kinds") or [])
    if kinds == ["oil"]:
        kind_txt = "第二章生油"
    elif kinds == ["gas_unified"]:
        kind_txt = "第四章油气统一"
    elif "oil" in kinds and "gas_unified" in kinds:
        kind_txt = "第二章生油 + 第四章油气统一"
    else:
        mode = meta.get("mode", "auto")
        kind_txt = {"oil": "第二章生油", "gas_unified": "第四章油气统一"}.get(mode, "自动路由")

    exp_mode = str(meta.get("expulsion_mode", "keep_porosity"))
    if exp_mode == "none":
        exp_txt = "自动破裂排烃已关闭"
    else:
        case_txt = "情形A" if exp_mode == "keep_porosity" else "情形B"
        frac_pc = float(meta.get("fracture_pressure_coeff", 2.0))
        recl_mode = str(meta.get("reclosing_mode", "pressure_coeff"))
        if recl_mode == "pressure_coeff":
            recl_pc = float(meta.get("reclosing_pressure_coeff", 1.2))
            exp_txt = f"破裂排烃({case_txt}) PC≥{frac_pc:.2f} → 再封闭 PC={recl_pc:.2f}"
        else:
            dp_res = float(meta.get("post_expulsion_dp_mpa", 0.0))
            exp_txt = f"破裂排烃({case_txt}) PC≥{frac_pc:.2f} → 残余 ΔP={dp_res:.1f} MPa"
    return f"郭模型：{kind_txt} | {exp_txt}"


def build_x_vs_time_figure(
    result: BasinSimulationResult,
    options: Mapping[str, Any] | None = None,
    dpi: int = 115,
) -> Figure:
    """Build BasinMod-style X vs. Time figure supporting overlay (single frame, multi-axis) or stacked subplots."""
    _configure_fonts()
    opts = dict(options or {})
    formation = str(opts.get("formation") or result.formation_names[-1])
    position = str(opts.get("position", "middle")).lower()
    spec_depth = opts.get("specified_depth_m")
    variables = list(opts.get("variables") or ["oil_gen_rate", "gas_gen_rate", "ro"])
    show_mat_win = bool(opts.get("show_maturity_windows", True))
    show_labels = bool(opts.get("show_formation_labels", True))
    overlay = bool(opts.get("overlay_curves", True))

    meta = {k: (lbl, unit) for k, lbl, unit in X_VS_TIME_VARS}
    variables = [v for v in variables if v in meta] or ["temp_c"]

    pos_cn = {"top": "顶界", "middle": "中部", "bottom": "底界"}.get(position, "中部")
    overlay_fm = formation
    if formation == "__SPECIFIED_DEPTH__":
        z_disp = float(spec_depth or 2000.0)
        matched_fm, _ = _resolve_present_depth_trajectory(result, z_disp)
        overlay_fm = matched_fm or ""
        target_title = f"现今深度 {z_disp:g} m（{matched_fm} 内追踪）" if matched_fm else f"现今深度 {z_disp:g} m"
    else:
        target_title = f"{formation} ({pos_cn})"
    palette = ["#0F766E", "#DC2626", "#7C3AED", "#1D4ED8", "#D97706", "#0284C7", "#BE123C"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-."]
    has_ro_mat = ("ro" in variables) and show_mat_win

    fig = Figure(figsize=(11.8 if has_ro_mat else 11.0, 6.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")

    if overlay or len(variables) == 1:
        ax = fig.add_subplot(111)
        ax._basin_primary_axis = True
        _style_axis(ax)

        # Group variables by unit (keeping Ro on its own axis so it never collides with TR %)
        unit_axes: dict[str, Any] = {}
        unit_vars: dict[str, list[str]] = {}
        unit_order: list[str] = []
        for v in variables:
            g_key = "__ro__" if v == "ro" else meta[v][1]
            if g_key not in unit_vars:
                unit_order.append(g_key)
                unit_vars[g_key] = []
            unit_vars[g_key].append(v)

        for g_idx, g_key in enumerate(unit_order):
            if g_idx == 0:
                ax_u = ax
            elif g_idx == 1:
                ax_u = ax.twinx()
                ax_u._basin_primary_axis = False
            else:
                ax_u = ax.twinx()
                ax_u._basin_primary_axis = False
                ax_u.spines["right"].set_position(("outward", 58 * (g_idx - 1)))
            unit_axes[g_key] = ax_u

        all_lines = []
        ro_ax = None
        for idx, var_key in enumerate(variables):
            lbl, unit = meta[var_key]
            g_key = "__ro__" if var_key == "ro" else unit
            ax_u = unit_axes[g_key]
            ages, y = _extract_time_series(result, formation, position, spec_depth, var_key)
            valid = np.isfinite(y)
            c = palette[idx % len(palette)]
            ls = linestyles[idx % len(linestyles)] if len(unit_vars[g_key]) > 1 else "-"
            (ln,) = ax_u.plot(ages[valid], y[valid], color=c, lw=2.2, ls=ls, zorder=4, label=f"{lbl} ({unit})")
            all_lines.append(ln)
            if var_key == "depth":
                ax_u.invert_yaxis()
            if var_key == "ro" and show_mat_win:
                ro_ax = ax_u
                _draw_horizontal_ro_windows(ax_u)

        # Overlay fluid-inclusion / tectonic expulsion markers on matching pressure axis
        if overlay_fm and getattr(result, "paleo_pressure_diagnostics", None):
            if any(v in ("pp_guo", "pp_guo_unc", "pp") for v in variables) and "MPa" in unit_axes:
                all_lines.extend(_overlay_paleo_pressure_points(unit_axes["MPa"], result, [overlay_fm], y_mode="pp"))
            elif any(v in ("op_guo", "op_guo_unc", "op_total") for v in variables) and "MPa" in unit_axes:
                all_lines.extend(_overlay_paleo_pressure_points(unit_axes["MPa"], result, [overlay_fm], y_mode="dp"))
            if any(v in ("pc_guo", "pc_guo_unc", "pc") for v in variables) and "无量纲" in unit_axes:
                all_lines.extend(_overlay_paleo_pressure_points(unit_axes["无量纲"], result, [overlay_fm], y_mode="pc"))

        # Keep maturity bands behind all curves when Ro is on a twin axis
        if ro_ax is not None and ro_ax is not ax:
            base_z = ro_ax.get_zorder()
            ro_ax.patch.set_visible(True)
            ro_ax.patch.set_facecolor("#FFFFFF")
            ax.set_zorder(base_z + 2)
            ax.patch.set_visible(False)
            for other_ax in unit_axes.values():
                if other_ax not in (ax, ro_ax):
                    other_ax.set_zorder(base_z + 3)

        for g_key in unit_order:
            ax_u = unit_axes[g_key]
            vlist = unit_vars[g_key]
            unit_txt = meta[vlist[0]][1]
            color_u = palette[variables.index(vlist[0]) % len(palette)] if len(vlist) == 1 else "#1E293B"
            label_u = f"{meta[vlist[0]][0]} ({unit_txt})" if len(vlist) == 1 else f"{' / '.join(meta[v][0].split()[0] for v in vlist)} ({unit_txt})"
            ax_u.set_ylabel(label_u, color=color_u, fontsize=13.5)
            ax_u.tick_params(axis="y", colors=color_u)

        ax.invert_xaxis()
        ax.set_xlabel("地质年代 Age (Ma)", fontsize=13.5)
        base_title = f"参数随时间演化 (X vs. Time) · {target_title}" if show_labels else "参数随时间演化 (X vs. Time)"
        has_guo_var = any(v in ("op_guo", "pp_guo", "pc_guo", "op_guo_unc", "pp_guo_unc", "pc_guo_unc") for v in variables)
        guo_note = _format_guo_status_note(result) if (has_guo_var and show_labels) else ""
        full_title = f"{base_title}\n{guo_note}" if guo_note else base_title
        ax.set_title(
            full_title,
            fontsize=13.2 if guo_note else 15.0,
            fontweight="bold",
            color="#1E3A5F",
        )
        ax.grid(True, ls=":", alpha=0.5, color="#94A3B8")
        ax.legend(all_lines, [ln.get_label() for ln in all_lines], fontsize=10.5, loc="upper left", framealpha=0.92)
        if ro_ax is not None:
            _add_maturity_colorbar(fig, list(unit_axes.values()), pad=0.03, shrink=1.0)
    else:
        n_sub = len(variables)
        axes = fig.subplots(n_sub, 1, sharex=True)
        ro_ax = None
        for i, (ax, var_key) in enumerate(zip(axes, variables)):
            ax._basin_primary_axis = True
            _style_axis(ax)
            lbl, unit = meta[var_key]
            ages, y = _extract_time_series(result, formation, position, spec_depth, var_key)
            valid = np.isfinite(y)
            c = palette[i % len(palette)]
            ax.plot(ages[valid], y[valid], color=c, lw=2.1, zorder=4, label=f"{lbl} ({unit})")
            ax.set_ylabel(f"{lbl}\n({unit})", color=c, fontsize=11.0)
            if var_key == "depth":
                ax.invert_yaxis()
            if var_key == "ro" and show_mat_win:
                ro_ax = ax
                _draw_horizontal_ro_windows(ax)
            if overlay_fm and getattr(result, "paleo_pressure_diagnostics", None):
                if var_key in ("pp_guo", "pp_guo_unc", "pp"):
                    _overlay_paleo_pressure_points(ax, result, [overlay_fm], y_mode="pp")
                elif var_key in ("op_guo", "op_guo_unc", "op_total"):
                    _overlay_paleo_pressure_points(ax, result, [overlay_fm], y_mode="dp")
                elif var_key in ("pc_guo", "pc_guo_unc", "pc"):
                    _overlay_paleo_pressure_points(ax, result, [overlay_fm], y_mode="pc")
            ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
            ax.legend(fontsize=9.5, loc="upper left", framealpha=0.92)
        axes[0].invert_xaxis()
        axes[-1].set_xlabel("地质年代 Age (Ma)", fontsize=13.5)
        base_title = f"多参数随时间演化 (X vs. Time) · {target_title}" if show_labels else "多参数随时间演化 (X vs. Time)"
        has_guo_var = any(v in ("op_guo", "pp_guo", "pc_guo", "op_guo_unc", "pp_guo_unc", "pc_guo_unc") for v in variables)
        guo_note = _format_guo_status_note(result) if (has_guo_var and show_labels) else ""
        full_title = f"{base_title}\n{guo_note}" if guo_note else base_title
        fig.suptitle(
            full_title,
            fontsize=13.2 if guo_note else 15.0,
            fontweight="bold",
            color="#1E3A5F",
        )
        if ro_ax is not None:
            _add_maturity_colorbar(fig, ro_ax, pad=0.02, shrink=1.0)
    return fig


def _draw_vertical_ro_windows(ax) -> None:
    """Draw unified vertical colored Ro maturity bands matching Burial History palette & alpha."""
    x_lo, x_hi = ax.get_xlim()
    bands = (
        (0.2, 0.5, MATURITY_RO_COLORS[0]),
        (0.5, 0.7, MATURITY_RO_COLORS[1]),
        (0.7, 1.0, MATURITY_RO_COLORS[2]),
        (1.0, 1.3, MATURITY_RO_COLORS[3]),
        (1.3, 2.0, MATURITY_RO_COLORS[4]),
        (2.0, 10.0, MATURITY_RO_COLORS[5]),
    )
    for lo, hi, col in bands:
        ax.axvspan(lo, hi, color=col, alpha=MATURITY_RO_ALPHA, zorder=0)
    for lv in (0.5, 0.7, 1.0, 1.3, 2.0):
        ax.axvline(lv, color="#64748B", lw=0.65, ls=":", alpha=0.75, zorder=1)
    ax.set_xlim(x_lo, x_hi)


def build_x_vs_depth_figure(
    result: BasinSimulationResult,
    options: Mapping[str, Any] | None = None,
    *,
    obs_ro_tvd: np.ndarray | Sequence[float] | None = None,
    obs_ro_val: np.ndarray | Sequence[float] | None = None,
    obs_bht_tvd: np.ndarray | Sequence[float] | None = None,
    obs_bht_temp: np.ndarray | Sequence[float] | None = None,
    result_no_sekiguchi: BasinSimulationResult | None = None,
    dpi: int = 115,
) -> Figure:
    """Build BasinMod-style X vs. Depth figure supporting overlay (top/bottom axes) or side-by-side tracks."""
    _configure_fonts()
    opts = dict(options or {})
    variables = list(opts.get("variables") or ["temp_c", "ro"])
    time_slice = float(opts.get("time_slice_ma", 0.0))
    show_grid = bool(opts.get("show_formation_grid", True))
    draw_bhts = bool(opts.get("draw_bhts", True))
    draw_ro = bool(opts.get("draw_measured_ro", True))
    draw_nosek = bool(opts.get("draw_no_sekiguchi", True))
    show_mat_win = bool(opts.get("show_maturity_windows", True))
    overlay = bool(opts.get("overlay_curves", False))
    ro_log_scale = bool(opts.get("ro_log_scale", False))

    meta = {k: (lbl, unit) for k, lbl, unit in X_VS_DEPTH_VARS}
    variables = [v for v in variables if v in meta] or ["temp_c"]

    t_idx = int(np.argmin(np.abs(result.ages_ma - time_slice)))
    actual_age = float(result.ages_ma[t_idx])
    is_present = abs(actual_age) < 1e-6

    z_prof = result.present_depth_m if is_present else result.snapshot_depths_m[t_idx]
    if len(z_prof) == 0:
        fig = Figure(figsize=(8, 5), dpi=dpi, facecolor="#FFFFFF")
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, f"在 {actual_age:.2f} Ma 时刻尚无沉积地层。", ha="center", va="center")
        ax.set_axis_off()
        return fig

    def get_depth_array(var_key: str) -> np.ndarray | None:
        if is_present:
            mapping = {
                "temp_c": result.present_temp_c,
                "ro": result.present_ro,
                "phi_pct": result.present_phi * 100.0,
                "k_bulk": result.present_k_bulk,
                "op_total": result.present_op_total_mpa,
                "op_comp": result.present_op_comp_mpa,
                "op_guo": result.present_op_guo_mpa,
                "op_guo_unc": result.present_op_guo_unconstrained_mpa if len(result.present_op_guo_unconstrained_mpa) == len(result.present_depth_m) else result.present_op_guo_mpa,
                "pp": result.present_pp_mpa,
                "pp_guo": result.present_pp_guo_mpa,
                "pp_guo_unc": result.present_pp_guo_unconstrained_mpa if len(result.present_pp_guo_unconstrained_mpa) == len(result.present_depth_m) else result.present_pp_guo_mpa,
                "hydro": result.present_hydro_mpa,
                "litho": result.present_litho_mpa,
                "pc": result.present_pc,
                "pc_guo": result.present_pc_guo,
                "pc_guo_unc": result.present_pc_guo_unconstrained if len(result.present_pc_guo_unconstrained) == len(result.present_depth_m) else result.present_pc_guo,
            }
            return mapping.get(var_key)
        snap_map = {
            "temp_c": result.snapshot_temps_c[t_idx],
            "ro": result.snapshot_ro[t_idx],
            "phi_pct": result.snapshot_phi[t_idx] * 100.0,
            "op_total": result.snapshot_op_total_mpa[t_idx],
            "op_comp": result.snapshot_op_comp_mpa[t_idx],
            "op_guo": result.snapshot_op_guo_mpa[t_idx] if t_idx < len(result.snapshot_op_guo_mpa) else None,
            "pp": result.snapshot_pp_mpa[t_idx],
            "pp_guo": result.snapshot_pp_guo_mpa[t_idx] if t_idx < len(result.snapshot_pp_guo_mpa) else None,
            "pc": result.snapshot_pc[t_idx],
            "pc_guo": result.snapshot_pc_guo[t_idx] if t_idx < len(result.snapshot_pc_guo) else None,
        }
        return snap_map.get(var_key)

    obs_z_ro = np.asarray(obs_ro_tvd if obs_ro_tvd is not None else [], dtype=float)
    obs_v_ro = np.asarray(obs_ro_val if obs_ro_val is not None else [], dtype=float)
    obs_z_bht = np.asarray(obs_bht_tvd if obs_bht_tvd is not None else [], dtype=float)
    obs_v_bht = np.asarray(obs_bht_temp if obs_bht_temp is not None else [], dtype=float)

    palette = ["#D62828", "#C026D3", "#0F766E", "#1D4ED8", "#D97706", "#7C3AED"]
    max_z = max(float(np.nanmax(z_prof)) * 1.04, 100.0)
    slice_txt = "0 Ma (现今)" if is_present else f"{actual_age:.2f} Ma (古剖面)"
    has_ro_mat = ("ro" in variables) and show_mat_win

    if overlay and len(variables) > 1:
        fig = Figure(figsize=(9.0 if has_ro_mat else 7.8, 7.2), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
        ax = fig.add_subplot(111)
        ax._basin_primary_axis = True
        _style_axis(ax)

        unit_order: list[str] = []
        unit_vars: dict[str, list[str]] = {}
        for v in variables:
            g_key = "__ro__" if v == "ro" else meta[v][1]
            if g_key not in unit_vars:
                unit_order.append(g_key)
                unit_vars[g_key] = []
            unit_vars[g_key].append(v)

        unit_axes: dict[str, Any] = {}
        for g_idx, g_key in enumerate(unit_order):
            if g_idx == 0:
                ax_u = ax
            elif g_idx == 1:
                ax_u = ax.twiny()
                ax_u._basin_primary_axis = False
            else:
                ax_u = ax.twiny()
                ax_u._basin_primary_axis = False
                ax_u.spines["top"].set_position(("outward", 42 * (g_idx - 1)))
            unit_axes[g_key] = ax_u

        all_handles, all_labels = [], []
        ro_ax = None
        for idx, var_key in enumerate(variables):
            lbl, unit = meta[var_key]
            g_key = "__ro__" if var_key == "ro" else unit
            ax_u = unit_axes[g_key]
            arr = get_depth_array(var_key)
            c = palette[idx % len(palette)]
            if arr is not None and len(arr) == len(z_prof):
                (ln,) = ax_u.plot(arr, z_prof, color=c, lw=2.2, zorder=4, label=f"模拟 {lbl}")
                all_handles.append(ln)
                all_labels.append(ln.get_label())

            if is_present and draw_nosek and result_no_sekiguchi is not None:
                if var_key == "temp_c":
                    (ln2,) = ax_u.plot(result_no_sekiguchi.present_temp_c, result_no_sekiguchi.present_depth_m, color="#457B9D", lw=1.4, ls="--", zorder=3, label="温度无校正对照")
                    all_handles.append(ln2)
                    all_labels.append(ln2.get_label())
                elif var_key == "ro":
                    (ln2,) = ax_u.plot(result_no_sekiguchi.present_ro, result_no_sekiguchi.present_depth_m, color="#64748B", lw=1.4, ls="--", zorder=3, label="Ro无校正对照")
                    all_handles.append(ln2)
                    all_labels.append(ln2.get_label())

            if is_present and var_key == "temp_c" and draw_bhts and len(obs_z_bht) > 0:
                sc = ax_u.scatter(obs_v_bht, obs_z_bht, color="#0F172A", marker="+", s=65, linewidths=1.8, zorder=6, label=f"实测 BHT ({len(obs_z_bht)}点)")
                all_handles.append(sc)
                all_labels.append(sc.get_label())

            if is_present and var_key == "ro" and draw_ro and len(obs_z_ro) > 0:
                sc = ax_u.scatter(obs_v_ro, obs_z_ro, color="#0F172A", edgecolor="#FFFFFF", s=44, zorder=6, label=f"实测 Ro ({len(obs_z_ro)}点)")
                all_handles.append(sc)
                all_labels.append(sc.get_label())

            if var_key == "ro":
                if ro_log_scale:
                    ax_u.set_xscale("log")
                    ax_u.set_xlim(0.1, 10.0)
                else:
                    ro_max = float(np.nanmax(arr)) if (arr is not None and len(arr) > 0 and np.isfinite(arr).any()) else 1.0
                    if is_present and draw_ro and len(obs_v_ro) > 0:
                        ro_max = max(ro_max, float(np.nanmax(obs_v_ro)))
                    ax_u.set_xlim(0.15, max(1.0, ro_max * 1.15))
                if show_mat_win:
                    ro_ax = ax_u
                    _draw_vertical_ro_windows(ax_u)

        # Keep maturity color bands strictly behind all curves & markers
        if ro_ax is not None and ro_ax is not ax:
            base_z = ro_ax.get_zorder()
            ro_ax.patch.set_visible(True)
            ro_ax.patch.set_facecolor("#FFFFFF")
            ax.set_zorder(base_z + 2)
            ax.patch.set_visible(False)
            for other_ax in unit_axes.values():
                if other_ax not in (ax, ro_ax):
                    other_ax.set_zorder(base_z + 3)

        for g_key in unit_order:
            ax_u = unit_axes[g_key]
            vlist = unit_vars[g_key]
            unit_txt = meta[vlist[0]][1]
            color_u = palette[variables.index(vlist[0]) % len(palette)] if len(vlist) == 1 else "#1E293B"
            label_u = f"{meta[vlist[0]][0]} ({unit_txt})" if len(vlist) == 1 else f"{' / '.join(meta[v][0].split()[0] for v in vlist)} ({unit_txt})"
            ax_u.set_xlabel(label_u, color=color_u, fontsize=13.5)
            ax_u.tick_params(axis="x", colors=color_u)

        if show_grid:
            x_left, x_right = ax.get_xlim()
            x_label_pos = x_right - 0.015 * (x_right - x_left)
            for fm_name in result.formation_names:
                trc = result.horizon_traces[fm_name]
                z_top = trc.depth_top_m[t_idx]
                if not np.isfinite(z_top):
                    continue
                ax.axhline(z_top, color="#334155", lw=0.75, ls="-", alpha=0.65, zorder=2)
                txt = ax.text(x_label_pos, z_top + 18, fm_name, ha="right", va="top", fontsize=11.5, color="#0F172A", zorder=5)
                txt._basin_text_role = "formation"

        ax.set_ylabel("垂深 TVD (m)", fontsize=13.5)
        ax.set_ylim(max_z, 0.0)
        ax.grid(True, ls=":", alpha=0.45, color="#94A3B8")
        if all_handles:
            ax.legend(all_handles, all_labels, fontsize=10.5, loc="lower left", framealpha=0.92)
        if ro_ax is not None:
            _add_maturity_colorbar(fig, list(unit_axes.values()), pad=0.025, shrink=1.0)
        fig.suptitle(f"参数随深度叠加剖面 (X vs. Depth Overlay) · {slice_txt}", fontsize=15.0, fontweight="bold", color="#1E3A5F")
        return fig

    n_tracks = len(variables)
    fig = Figure(figsize=(max(5.5, 4.3 * n_tracks) + (1.2 if has_ro_mat else 0.0), 6.5), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(1, n_tracks, sharey=True)
    if n_tracks == 1:
        axes = [axes]

    ro_track_ax = None
    for idx, (ax, var_key) in enumerate(zip(axes, variables)):
        ax._basin_primary_axis = True
        _style_axis(ax)
        lbl, unit = meta[var_key]
        arr = get_depth_array(var_key)
        c = palette[idx % len(palette)]
        if arr is not None and len(arr) == len(z_prof):
            ax.plot(arr, z_prof, color=c, lw=2.2, zorder=4, label=f"模拟 {lbl}")
        else:
            ax.text(0.5, 0.5, "该历史切片未记录此属性\n（请切至 0 Ma 查看）", ha="center", va="center", transform=ax.transAxes, fontsize=8.5, color="#64748B")

        if is_present and draw_nosek and result_no_sekiguchi is not None:
            if var_key == "temp_c":
                ax.plot(result_no_sekiguchi.present_temp_c, result_no_sekiguchi.present_depth_m, color="#457B9D", lw=1.5, ls="--", zorder=3, label="无温度校正对照")
            elif var_key == "ro":
                ax.plot(result_no_sekiguchi.present_ro, result_no_sekiguchi.present_depth_m, color="#457B9D", lw=1.5, ls="--", zorder=3, label="无温度校正对照")

        if is_present and var_key == "temp_c" and draw_bhts and len(obs_z_bht) > 0:
            ax.scatter(obs_v_bht, obs_z_bht, color="#DC2626", edgecolor="#0F172A", marker="D", s=42, zorder=5, label=f"实测 BHT ({len(obs_z_bht)}点)")

        if is_present and var_key == "ro" and draw_ro and len(obs_z_ro) > 0:
            ax.scatter(obs_v_ro, obs_z_ro, color="#E63946", edgecolor="#0F172A", s=42, zorder=5, label=f"实测 Ro ({len(obs_z_ro)}点)")

        if var_key == "ro":
            if ro_log_scale:
                ax.set_xscale("log")
                ax.set_xlim(0.1, 10.0)
            else:
                ro_max = float(np.nanmax(arr)) if (arr is not None and len(arr) > 0 and np.isfinite(arr).any()) else 1.0
                if is_present and draw_ro and len(obs_v_ro) > 0:
                    ro_max = max(ro_max, float(np.nanmax(obs_v_ro)))
                ax.set_xlim(0.15, max(1.0, ro_max * 1.15))
            if show_mat_win:
                ro_track_ax = ax
                _draw_vertical_ro_windows(ax)

        ax.set_xlabel(f"{lbl} ({unit})", fontsize=13.0)
        ax.set_title(lbl, fontsize=13.5, fontweight="bold", color="#1E3A5F")
        ax.grid(True, ls=":", alpha=0.48, color="#94A3B8")
        if ax.get_legend_handles_labels()[0]:
            leg_loc = "lower left" if var_key == "temp_c" else ("upper right" if var_key == "ro" else "best")
            ax.legend(fontsize=10.0, loc=leg_loc, framealpha=0.92)

    if show_grid:
        x_left, x_right = axes[0].get_xlim()
        x_label_pos = x_right - 0.015 * (x_right - x_left)
        for fm_name in result.formation_names:
            trc = result.horizon_traces[fm_name]
            z_top = trc.depth_top_m[t_idx]
            if not np.isfinite(z_top):
                continue
            for a in axes:
                a.axhline(z_top, color="#94A3B8", lw=0.65, ls=":", zorder=2)
            txt = axes[0].text(x_label_pos, z_top + 18, fm_name, ha="right", va="top", fontsize=11.5, color="#0F172A", zorder=5)
            txt._basin_text_role = "formation"

    axes[0].set_ylabel("垂深 TVD (m)", fontsize=13.5)
    axes[0].set_ylim(max_z, 0.0)
    if ro_track_ax is not None:
        _add_maturity_colorbar(fig, list(axes), pad=0.02, shrink=1.0)
    fig.suptitle(f"参数随深度剖面 (X vs. Depth) · {slice_txt}", fontsize=15.0, fontweight="bold", color="#1E3A5F")
    return fig


def apply_figure_style(fig: Figure, style: Any) -> None:
    """Apply shared FigureStyle in-place via the global unified typography engine."""
    if style is None:
        return
    from ..charts import apply_typography

    font_fam = str(getattr(style, "font_family", "Microsoft YaHei") or "Microsoft YaHei")
    matplotlib.rcParams["font.sans-serif"] = [font_fam, "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    apply_typography(fig, style, update_grid=True, preserve_colors=True)


def build_custom_graph_export_tables(
    graph_kind: str,
    options: Mapping[str, Any] | None,
    result: BasinSimulationResult,
    *,
    obs_ro_tvd: np.ndarray | Sequence[float] | None = None,
    obs_ro_val: np.ndarray | Sequence[float] | None = None,
    obs_bht_tvd: np.ndarray | Sequence[float] | None = None,
    obs_bht_temp: np.ndarray | Sequence[float] | None = None,
    result_no_sekiguchi: BasinSimulationResult | None = None,
) -> dict[str, tuple[list[str], list[list[float | str]]]]:
    """Extract exact plotted numeric tables for Burial History, X vs. Time, or X vs. Depth export."""
    opts = dict(options or {})

    def clean_num(val: float) -> float | str:
        return round(float(val), 6) if np.isfinite(val) else ""

    if graph_kind == "x_vs_time":
        formation = str(opts.get("formation") or result.formation_names[-1])
        position = str(opts.get("position", "middle")).lower()
        spec_depth = opts.get("specified_depth_m")
        meta = {k: (lbl, unit) for k, lbl, unit in X_VS_TIME_VARS}
        variables = [v for v in (opts.get("variables") or ["temp_c", "ro"]) if v in meta] or ["temp_c"]

        headers = ["Age (Ma)"] + [f"{meta[v][0]} ({meta[v][1]})" for v in variables]
        series = [_extract_time_series(result, formation, position, spec_depth, v)[1] for v in variables]
        rows: list[list[float | str]] = []
        for i, age in enumerate(result.ages_ma):
            vals = [s[i] for s in series]
            if not any(np.isfinite(v) for v in vals):
                continue
            rows.append([round(float(age), 4), *(clean_num(v) for v in vals)])
        return {"参数随时间变化": (headers, rows)}

    if graph_kind == "x_vs_depth":
        meta = {k: (lbl, unit) for k, lbl, unit in X_VS_DEPTH_VARS}
        variables = [v for v in (opts.get("variables") or ["temp_c", "ro"]) if v in meta] or ["temp_c"]
        time_slice = float(opts.get("time_slice_ma", 0.0))
        draw_bhts = bool(opts.get("draw_bhts", True))
        draw_ro = bool(opts.get("draw_measured_ro", True))
        draw_nosek = bool(opts.get("draw_no_sekiguchi", True))

        t_idx = int(np.argmin(np.abs(result.ages_ma - time_slice)))
        actual_age = float(result.ages_ma[t_idx])
        is_present = abs(actual_age) < 1e-6
        z_prof = result.present_depth_m if is_present else result.snapshot_depths_m[t_idx]

        def get_depth_array(var_key: str) -> np.ndarray | None:
            if is_present:
                return {
                    "temp_c": result.present_temp_c,
                    "ro": result.present_ro,
                    "phi_pct": result.present_phi * 100.0,
                    "k_bulk": result.present_k_bulk,
                    "op_total": result.present_op_total_mpa,
                    "op_comp": result.present_op_comp_mpa,
                    "op_guo": result.present_op_guo_mpa,
                    "op_guo_unc": result.present_op_guo_unconstrained_mpa if len(result.present_op_guo_unconstrained_mpa) == len(result.present_depth_m) else result.present_op_guo_mpa,
                    "pp": result.present_pp_mpa,
                    "pp_guo": result.present_pp_guo_mpa,
                    "pp_guo_unc": result.present_pp_guo_unconstrained_mpa if len(result.present_pp_guo_unconstrained_mpa) == len(result.present_depth_m) else result.present_pp_guo_mpa,
                    "hydro": result.present_hydro_mpa,
                    "litho": result.present_litho_mpa,
                    "pc": result.present_pc,
                    "pc_guo": result.present_pc_guo,
                    "pc_guo_unc": result.present_pc_guo_unconstrained if len(result.present_pc_guo_unconstrained) == len(result.present_depth_m) else result.present_pc_guo,
                }.get(var_key)
            return {
                "temp_c": result.snapshot_temps_c[t_idx],
                "ro": result.snapshot_ro[t_idx],
                "phi_pct": result.snapshot_phi[t_idx] * 100.0,
                "op_total": result.snapshot_op_total_mpa[t_idx],
                "op_comp": result.snapshot_op_comp_mpa[t_idx],
                "op_guo": result.snapshot_op_guo_mpa[t_idx] if t_idx < len(result.snapshot_op_guo_mpa) else None,
                "pp": result.snapshot_pp_mpa[t_idx],
                "pp_guo": result.snapshot_pp_guo_mpa[t_idx] if t_idx < len(result.snapshot_pp_guo_mpa) else None,
                "pc": result.snapshot_pc[t_idx],
                "pc_guo": result.snapshot_pc_guo[t_idx] if t_idx < len(result.snapshot_pc_guo) else None,
            }.get(var_key)

        headers = ["TVD (m)"]
        cols: list[np.ndarray | None] = []
        for v in variables:
            lbl, unit = meta[v]
            headers.append(f"{lbl} ({unit})")
            cols.append(get_depth_array(v))
            if is_present and draw_nosek and result_no_sekiguchi is not None:
                if v == "temp_c":
                    headers.append("无温度校正对照温度 (°C)")
                    cols.append(np.interp(z_prof, result_no_sekiguchi.present_depth_m, result_no_sekiguchi.present_temp_c))
                elif v == "ro":
                    headers.append("无温度校正对照 Easy%Ro (%)")
                    cols.append(np.interp(z_prof, result_no_sekiguchi.present_depth_m, result_no_sekiguchi.present_ro))

        rows = []
        for i, z in enumerate(z_prof):
            row: list[float | str] = [round(float(z), 3)]
            for arr in cols:
                row.append(clean_num(arr[i]) if (arr is not None and i < len(arr)) else "")
            rows.append(row)

        tables: dict[str, tuple[list[str], list[list[float | str]]]] = {"参数随深度剖面": (headers, rows)}
        obs_z_ro = np.asarray(obs_ro_tvd if obs_ro_tvd is not None else [], dtype=float)
        obs_v_ro = np.asarray(obs_ro_val if obs_ro_val is not None else [], dtype=float)
        if is_present and draw_ro and len(obs_z_ro) > 0:
            tables["实测Ro"] = (
                ["TVD (m)", "实测 Ro (%)"],
                [[round(float(z), 3), round(float(v), 4)] for z, v in zip(obs_z_ro, obs_v_ro)],
            )
        obs_z_bht = np.asarray(obs_bht_tvd if obs_bht_tvd is not None else [], dtype=float)
        obs_v_bht = np.asarray(obs_bht_temp if obs_bht_temp is not None else [], dtype=float)
        if is_present and draw_bhts and len(obs_z_bht) > 0:
            tables["实测BHT"] = (
                ["TVD (m)", "实测地温 BHT (°C)"],
                [[round(float(z), 3), round(float(t), 2)] for z, t in zip(obs_z_bht, obs_v_bht)],
            )
        return tables

    if graph_kind == "burial":
        selected_fms = list(opts.get("selected_formations") or result.formation_names)
        selected_fms = [fm for fm in result.formation_names if fm in selected_fms] or list(result.formation_names)
        headers = ["Age (Ma)"]
        for fm in selected_fms:
            headers.extend([f"{fm}_顶深(m)", f"{fm}_底深(m)", f"{fm}_中点温度(°C)", f"{fm}_中点Ro(%)"])
        rows = []
        for i, age in enumerate(result.ages_ma):
            row = [round(float(age), 4)]
            has_any = False
            for fm in selected_fms:
                trc = result.horizon_traces[fm]
                vals = (trc.depth_top_m[i], trc.depth_base_m[i], trc.temp_mid_c[i], trc.ro_mid[i])
                if any(np.isfinite(v) for v in vals):
                    has_any = True
                row.extend(clean_num(v) for v in vals)
            if has_any:
                rows.append(row)
        return {"埋藏史数据": (headers, rows)}

    raise ValueError(f"Unsupported graph kind for data export: {graph_kind}")


def export_custom_graph_data(
    target_path: str | Path,
    graph_kind: str,
    options: Mapping[str, Any] | None,
    result: BasinSimulationResult,
    *,
    obs_ro_tvd: np.ndarray | Sequence[float] | None = None,
    obs_ro_val: np.ndarray | Sequence[float] | None = None,
    obs_bht_tvd: np.ndarray | Sequence[float] | None = None,
    obs_bht_temp: np.ndarray | Sequence[float] | None = None,
    result_no_sekiguchi: BasinSimulationResult | None = None,
) -> Path:
    """Export exact plotted data of a custom BasinMod graph to Excel (.xlsx) or CSV (.csv)."""
    import csv

    tables = build_custom_graph_export_tables(
        graph_kind,
        options,
        result,
        obs_ro_tvd=obs_ro_tvd,
        obs_ro_val=obs_ro_val,
        obs_bht_tvd=obs_bht_tvd,
        obs_bht_temp=obs_bht_temp,
        result_no_sekiguchi=result_no_sekiguchi,
    )
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.Workbook()
        first = True
        for sheet_name, (headers, rows) in tables.items():
            ws = wb.active if first else wb.create_sheet(sheet_name[:31])
            ws.title = sheet_name[:31]
            first = False
            ws.append(headers)
            for row in rows:
                ws.append(row)
        wb.save(path)
    else:
        primary_headers, primary_rows = next(iter(tables.values()))
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(primary_headers)
            writer.writerows(primary_rows)
    return path


def build_inversion_comparison_figure(inv_result: Mapping[str, Any], dpi: int = 110) -> Figure:
    """Build 2- or 3-panel before/after calibration comparison figure for thermal/erosion inversion."""
    from .solver import compute_rifting_heat_flow_history

    _configure_fonts()
    before_res: BasinSimulationResult = inv_result["before_result"]
    after_res: BasinSimulationResult = inv_result["after_result"]
    before_m = inv_result["before_metrics"]
    after_m = inv_result["after_metrics"]
    obs_ro_tvd = np.asarray(inv_result.get("obs_ro_tvd", []), dtype=float)
    obs_ro_val = np.asarray(inv_result.get("obs_ro_val", []), dtype=float)
    obs_bht_tvd = np.asarray(inv_result.get("obs_bht_tvd", []), dtype=float)
    obs_bht_temp = np.asarray(inv_result.get("obs_bht_temp", []), dtype=float)
    mode = str(inv_result.get("mode", "paleo_hf"))
    strategy = str(inv_result.get("strategy", "scale_paleo"))
    show_bht = (mode == "joint_bht_ro") or (len(obs_bht_tvd) > 0)

    n_cols = 3 if show_bht else 2
    fig = Figure(figsize=(10.5 if show_bht else 8.8, 4.4), dpi=dpi, layout="constrained", facecolor="#FFFFFF")
    axes = fig.subplots(1, n_cols)
    for ax in axes:
        ax._basin_primary_axis = True
        _style_axis(ax)

    max_z = max(float(np.nanmax(after_res.present_depth_m)) * 1.04, 100.0)
    col_i = 0

    # Panel A (optional): Present-day Temperature vs BHT
    if show_bht:
        ax_t = axes[col_i]
        col_i += 1
        ax_t.plot(before_res.present_temp_c, before_res.present_depth_m, color="#94A3B8", lw=1.8, ls="--", label="反演前")
        ax_t.plot(after_res.present_temp_c, after_res.present_depth_m, color="#DC2626", lw=2.3, label="反演后")
        if len(obs_bht_tvd) > 0:
            ax_t.scatter(obs_bht_temp, obs_bht_tvd, color="#0F172A", marker="D", s=44, zorder=5, label=f"实测 BHT ({len(obs_bht_tvd)})")
        ax_t.set_ylim(max_z, 0.0)
        ax_t.set_xlabel("温度 (°C)", fontsize=10.5)
        ax_t.set_ylabel("垂深 TVD (m)", fontsize=10.5)
        ax_t.set_title("地温 BHT 标定", fontsize=11.5, fontweight="bold", color="#1E3A5F")
        ax_t.grid(True, ls=":", alpha=0.5, color="#94A3B8")
        ax_t.legend(fontsize=8.5, loc="lower left", framealpha=0.92)

    # Panel B: Easy%Ro Calibration Before vs After
    ax_r = axes[col_i]
    col_i += 1
    ax_r.plot(before_res.present_ro, before_res.present_depth_m, color="#94A3B8", lw=1.8, ls="--", label="反演前")
    ax_r.plot(after_res.present_ro, after_res.present_depth_m, color="#0F766E", lw=2.4, label="反演后")
    if len(obs_ro_tvd) > 0:
        ax_r.scatter(obs_ro_val, obs_ro_tvd, color="#E11D48", edgecolor="#0F172A", s=44, zorder=5, label=f"实测 Ro ({len(obs_ro_tvd)})")
    ax_r.set_ylim(max_z, 0.0)
    ro_max = max(
        float(np.nanmax(before_res.present_ro)) if len(before_res.present_ro) else 1.0,
        float(np.nanmax(after_res.present_ro)) if len(after_res.present_ro) else 1.0,
        float(np.nanmax(obs_ro_val)) if len(obs_ro_val) else 1.0,
    )
    ax_r.set_xlim(0.15, max(1.0, ro_max * 1.15))
    ax_r.set_xlabel("Easy%Ro (%)", fontsize=10.5)
    if show_bht:
        ax_r.tick_params(axis="y", labelleft=False)
    else:
        ax_r.set_ylabel("垂深 TVD (m)", fontsize=10.5)
    ax_r.set_title("Ro 标定对比", fontsize=11.5, fontweight="bold", color="#1E3A5F")
    ax_r.grid(True, ls=":", alpha=0.5, color="#94A3B8")
    ax_r.legend(fontsize=8.5, loc="lower left", framealpha=0.92)

    # Panel C: Heat Flow History Comparison (for HF modes) or 1D Objective Valley Curve (for Erosion mode)
    ax_p = axes[col_i]
    trace = inv_result.get("trace") or []
    is_1d = bool(inv_result.get("is_1d_param", False))

    def _hf_curve(pl: Mapping[str, Any], ages_arr: np.ndarray) -> np.ndarray:
        th_m = str(pl.get("options", {}).get("thermal_model", "transient")).lower()
        if th_m == "rifting" and pl.get("rifting_episodes"):
            return compute_rifting_heat_flow_history(ages_arr, pl["rifting_episodes"])
        rows = sorted(
            [(float(r["age_ma"]), float(r["heat_flow_mw_m2"])) for r in (pl.get("heat_flow_history") or [])],
            key=lambda it: it[0],
        )
        if not rows:
            return np.full_like(ages_arr, 50.0, dtype=float)
        return np.interp(ages_arr, [p[0] for p in rows], [p[1] for p in rows])

    if strategy != "erosion":
        ages_plot = np.linspace(float(after_res.ages_ma[0]), 0.0, 180)
        q_before = _hf_curve(inv_result["before_payload"], ages_plot)
        q_after = _hf_curve(inv_result["updated_payload"], ages_plot)
        ax_p.plot(ages_plot, q_before, color="#94A3B8", lw=1.9, ls="--", label="反演前热流")
        ax_p.plot(ages_plot, q_after, color="#EA580C", lw=2.4, label="反演后热流")
        ax_p.fill_between(ages_plot, np.minimum(q_before, q_after), np.maximum(q_before, q_after), color="#FDBA74", alpha=0.25)
        ax_p.invert_xaxis()
        ax_p.set_xlabel("年代 (Ma)", fontsize=10.5)
        ax_p.set_ylabel("基底热流 (mW/m²)", fontsize=10.5)
        ax_p.set_title("基底热流对比", fontsize=11.5, fontweight="bold", color="#1E3A5F")
        ax_p.grid(True, ls=":", alpha=0.5, color="#94A3B8")
        ax_p.legend(fontsize=8.5, loc="best", framealpha=0.92)
    elif is_1d and trace:
        pts = sorted([(float(t["x0"]), float(t["objective"])) for t in trace if np.isfinite(t["objective"])], key=lambda kv: kv[0])
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        best_i = int(np.argmin(ys))
        ax_p.plot(xs, ys, "-o", color="#2563EB", lw=2.0, markersize=4.5, label="目标误差")
        ax_p.scatter([xs[best_i]], [ys[best_i]], color="#DC2626", marker="*", s=160, zorder=6, label=f"最优: {xs[best_i]:.1f}")
        ax_p.set_xlabel(str(inv_result.get("param_label", "剥蚀厚度 (m)")), fontsize=10.5)
        ax_p.set_ylabel("Ro 目标误差", fontsize=10.5)
        ax_p.set_title("目标误差响应曲线", fontsize=11.5, fontweight="bold", color="#1E3A5F")
        ax_p.grid(True, ls=":", alpha=0.5, color="#94A3B8")
        ax_p.legend(fontsize=8.5, loc="best", framealpha=0.92)
    else:
        evals = [float(t["eval"]) for t in trace]
        objs = [float(t["objective"]) for t in trace]
        ax_p.plot(evals, objs, "-o", color="#2563EB", lw=1.9, markersize=4.0, label="寻优误差")
        ax_p.set_xlabel("正演次序", fontsize=10.5)
        ax_p.set_ylabel("Ro 目标误差", fontsize=10.5)
        ax_p.set_title("反演收敛过程", fontsize=11.5, fontweight="bold", color="#1E3A5F")
        ax_p.grid(True, ls=":", alpha=0.5, color="#94A3B8")
        ax_p.legend(fontsize=8.5, loc="best", framealpha=0.92)

    return fig


