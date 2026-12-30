"""Reusable figures for desktop display and standalone PNG exports."""
from pathlib import Path
import os
from dataclasses import dataclass, asdict
import json

import numpy as np

from .runtime import user_data_root
os.environ.setdefault("MPLCONFIGDIR", str(user_data_root() / "outputs" / "matplotlib_cache"))
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator
from matplotlib.text import Text
from matplotlib import rcParams, rc_context
rcParams.setdefault("savefig.facecolor", "white")
if not isinstance(rcParams.get("savefig.dpi"), (int, float)) or float(rcParams.get("savefig.dpi", 0)) < 300:
    rcParams["savefig.dpi"] = 300
from .evaluation import paired_points, metrics
from .well_points import gap_limit


@dataclass
class FigureStyle:
    font_family: str = "Arial"
    font_size: float = 11
    title_size: float = 14
    show_title: bool = True
    title: str = ""
    width_cm: float = 18
    height_cm: float = 13
    dpi: int = 300
    point_size: float = 12
    alpha: float = .5
    grid: bool = True
    axis_label_size: float | None = None
    tick_size: float | None = None
    legend_size: float | None = None
    annotation_size: float | None = None
    colorbar_label_size: float | None = None
    colorbar_tick_size: float | None = None

    def validate(self):
        for name, low, high in (("font_size", 5, 36), ("title_size", 5, 48), ("width_cm", 5, 50),
                                ("height_cm", 5, 50), ("dpi", 72, 600), ("point_size", 1, 100), ("alpha", .05, 1)):
            value = getattr(self, name)
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"绘图设置 {name} 必须在 {low} 至 {high} 之间")
        for name in ('axis_label_size','tick_size','legend_size','annotation_size','colorbar_label_size','colorbar_tick_size'):
            value=getattr(self,name)
            if value is not None and (not np.isfinite(value) or not 5<=value<=36):raise ValueError(f'绘图设置 {name} 必须在 5 至 36 之间')
        if not self.font_family.strip(): raise ValueError("字体不能为空")
        if (self.width_cm / 2.54 * self.dpi) * (self.height_cm / 2.54 * self.dpi) > 40_000_000:
            raise ValueError("导出图片超过 4000 万像素，请降低尺寸或 DPI")
        return self

    def save(self, path):
        self.validate(); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        try: return cls(**json.loads(Path(path).read_text(encoding="utf-8"))).validate()
        except (OSError, ValueError, TypeError): return cls()


PALETTE = ["#236889", "#c18555", "#58958b", "#8c80a9", "#a98f43", "#6d899e"]


def figure_shell(style=None):
    style = (style or FigureStyle()).validate()
    return Figure(figsize=(style.width_cm / 2.54, style.height_cm / 2.54), dpi=100, layout="constrained")


def apply_typography(figure, style, title_axes=None, *, update_grid=False, preserve_colors=False):
    """Unified in-place typography & grid styling for all software plots (preserves zoom/pan/limits)."""
    if style is None:
        return figure
    font_fam = str(getattr(style, "font_family", "Microsoft YaHei") or "Microsoft YaHei").strip() or "Microsoft YaHei"
    font_chain = [font_fam, "Microsoft YaHei", "SimHei", "DejaVu Sans"]

    axis_sz = float(getattr(style, "axis_label_size", None) or getattr(style, "font_size", 11.0))
    tick_sz = float(getattr(style, "tick_size", None) or getattr(style, "font_size", 11.0))
    leg_sz = float(getattr(style, "legend_size", None) or getattr(style, "font_size", 11.0))
    title_sz = float(getattr(style, "title_size", None) or axis_sz + 1.5)
    ann_raw = getattr(style, "annotation_size", None)
    ann_sz = float(ann_raw) if ann_raw is not None else None
    cbar_lbl_raw = getattr(style, "colorbar_label_size", None)
    cbar_lbl_sz = float(cbar_lbl_raw) if cbar_lbl_raw is not None else axis_sz
    cbar_tick_raw = getattr(style, "colorbar_tick_size", None)
    cbar_tick_sz = float(cbar_tick_raw) if cbar_tick_raw is not None else tick_sz
    show_title = bool(getattr(style, "show_title", True))
    custom_title = str(getattr(style, "title", "") or "").strip()
    show_grid = bool(getattr(style, "grid", True))

    if not preserve_colors:
        for text in figure.findobj(Text):
            text.set_fontfamily(font_chain)
            text.set_fontsize(style.font_size)
            text.set_color("#263c4a")

    primary_axes = [a for a in figure.axes if a.get_label() != "<colorbar>"]
    base_axes = [a for a in primary_axes if getattr(a, "_basin_primary_axis", a.patch.get_visible())] or primary_axes
    is_single_panel = len(base_axes) == 1

    for ax in figure.axes:
        is_cbar = ax.get_label() == "<colorbar>"
        ax.xaxis.label.set_fontfamily(font_chain)
        ax.xaxis.label.set_fontsize(cbar_lbl_sz if is_cbar else axis_sz)
        ax.yaxis.label.set_fontfamily(font_chain)
        ax.yaxis.label.set_fontsize(cbar_lbl_sz if is_cbar else axis_sz)
        ax.tick_params(axis="both", which="both", labelsize=cbar_tick_sz if is_cbar else tick_sz)
        for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            lbl.set_fontfamily(font_chain)
        for axis in (ax.xaxis, ax.yaxis):
            ot = axis.get_offset_text()
            if ot is not None:
                ot.set_fontfamily(font_chain)
                ot.set_fontsize(cbar_tick_sz if is_cbar else tick_sz)
        for txt in ax.texts:
            txt.set_fontfamily(font_chain)
            role = getattr(txt, "_basin_text_role", "")
            if ann_sz is not None:
                if role == "formation":
                    txt.set_fontsize(ann_sz if is_single_panel else max(ann_sz - 1.5, 8.0))
                elif role == "contour":
                    txt.set_fontsize(max(ann_sz - 1.0, 7.5) if is_single_panel else max(ann_sz - 2.0, 7.0))
                elif not preserve_colors:
                    txt.set_fontsize(ann_sz)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontfamily(font_chain)
                text.set_fontsize(leg_sz)
            if legend.get_title() is not None:
                legend.get_title().set_fontfamily(font_chain)
                legend.get_title().set_fontsize(leg_sz)
        if update_grid and (not is_cbar) and (ax in base_axes):
            if show_grid:
                if preserve_colors:
                    ax.grid(True, ls=":", alpha=0.48, color="#94A3B8")
                else:
                    ax.grid(True, color="#d6e1e8", linewidth=0.6, alpha=0.65)
            else:
                ax.grid(False)

    targets = primary_axes if title_axes is None else list(title_axes)
    sup = getattr(figure, "_suptitle", None)
    has_sup = sup is not None
    if has_sup:
        if not hasattr(figure, "_default_suptitle"):
            figure._default_suptitle = sup.get_text()
        if not show_title:
            sup.set_text("")
        else:
            sup.set_text(custom_title or getattr(figure, "_default_suptitle", sup.get_text()))
            sup.set_fontfamily(font_chain)
            sup.set_fontsize(title_sz)
    elif custom_title and show_title and title_axes is None and not is_single_panel:
        figure.suptitle(
            custom_title,
            fontsize=title_sz,
            fontfamily=font_chain,
            fontweight="bold",
            color="#1E3A5F" if preserve_colors else "#263c4a",
        )

    for ax in targets:
        if ax.get_label() == "<colorbar>":
            continue
        if not hasattr(ax, "_default_plot_title"):
            ax._default_plot_title = ax.get_title()
        base_t = getattr(ax, "_default_plot_title", "")
        apply_custom_here = bool(
            custom_title
            and (
                title_axes is not None
                or (is_single_panel and ax is base_axes[0] and not has_sup)
            )
        )
        if not show_title:
            if title_axes is not None or is_single_panel:
                ax.set_title("")
        elif apply_custom_here:
            kw = dict(fontsize=title_sz, fontfamily=font_chain, fontweight=700)
            if preserve_colors:
                kw["color"] = "#1E3A5F"
            else:
                kw["pad"] = 14
            ax.set_title(custom_title, **kw)
        elif base_t:
            sub_sz = title_sz if (is_single_panel or title_axes is not None) else max(title_sz - 1.5, 9.0)
            kw = dict(fontsize=sub_sz, fontfamily=font_chain, fontweight=700)
            if preserve_colors:
                kw["color"] = "#1E3A5F"
            else:
                kw["pad"] = 14
            ax.set_title(base_t, **kw)
    return figure


def finish_style(figure, style=None):
    style = style or FigureStyle()
    for ax in figure.axes:
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ax.spines.values(): spine.set_color("#87939d"); spine.set_linewidth(.7)
        ax.tick_params(colors="#344550", width=.7, length=3)
        ax.set_axisbelow(True)
        ax.grid(style.grid, color="#e7edf0", linewidth=.6) if style.grid else ax.grid(False)
        legend = ax.get_legend()
        if legend: legend.set_frame_on(False)
    return apply_typography(figure,style)


def training_figure(history, style=None, *, target_unit="MPa"):
    figure = figure_shell(style)
    ax = figure.subplots()
    ax.plot(history["epoch"], history["train_data"], label="Training data MSE", color="#23628b")
    if "validation_data" in history:
        ax.plot(history["epoch"], history["validation_data"], label="Validation data MSE", color="#c18555", linewidth=1.6)
    unit=history['iteration_unit'].iloc[0] if 'iteration_unit' in history else 'epochs'
    ylabel = f"MSE ({target_unit}²)" if target_unit else "MSE"
    ax.set(xlabel={'trees':'Number of trees','boosting_rounds':'Boosting round'}.get(unit,'Epoch'), ylabel=ylabel, title="Training and internal validation" if "validation_data" in history else "Final refit: fixed iterations, no validation or blind wells")
    ax.grid(alpha=.2); ax.legend()
    return finish_style(figure, style)


def pressure_figure(frame, well, style=None, observations=None, max_gap_m=0, source_label=None, *, target_name="Pressure", target_unit="MPa", non_negative=True):
    frame = frame.loc[frame.well.astype(str) == str(well)].sort_values("Depth", kind="stable")
    if frame.empty:
        raise ValueError("未找到该井的预测数据")
    figure = figure_shell(style); ax = figure.subplots()
    depth = frame.Depth.to_numpy(dtype=float)
    differences = np.diff(depth); positive = differences[np.isfinite(differences) & (differences > 0)]
    breaks = np.flatnonzero(differences > gap_limit(depth, max_gap_m)) + 1 if len(positive) else np.array([], dtype=int)
    for field, label, color in (("Pp", "Reference", "#c47b31"), ("Pp_pred", "Prediction", "#23628b")):
        if observations is not None and field == "Pp": continue
        if field in frame:
            values = frame[field].to_numpy(dtype=float)
            ax.plot(np.insert(values, breaks, np.nan), np.insert(depth, breaks, np.nan), label=label, color=color, linewidth=1.1)
    if observations is not None:
        points = observations.loc[observations.well.astype(str) == str(well)]
        valid = np.isfinite(points.Depth) & (points.Depth >= 0) & np.isfinite(points.Pp) & ((points.Pp >= 0) if non_negative else True)
        matched = points.match_status.isin(["matched_exact", "matched_interpolated"])
        shown = points.loc[valid & matched]
        obs_label = "Measured pressure" if target_name == "Pressure" else f"Measured {target_name}"
        if len(shown): ax.scatter(shown.Pp, shown.Depth, marker="o", s=38, facecolor="#c77d45", edgecolor="white", linewidth=.8, zorder=4, label=obs_label)
        unmatched = points.loc[valid & ~matched]
        if len(unmatched): ax.scatter(unmatched.Pp, unmatched.Depth, marker="x", s=38, color="#9a6266", linewidth=1.2, zorder=4, label="Unmatched measurement")
    xlabel = f"{target_name} ({target_unit})" if target_unit else str(target_name)
    ax.invert_yaxis(); ax.set(xlabel=xlabel, ylabel="Depth (m)", title=str(well))
    ax.grid(alpha=.2); ax.legend()
    if source_label: figure.supxlabel(source_label)
    return finish_style(figure, style)


def folds_figure(frame, style=None, *, target_unit="MPa"):
    figure = figure_shell(style); ax = figure.subplots()
    positions = np.arange(len(frame))
    ax.bar(positions - .18, frame.mae, .36, label="MAE")
    ax.bar(positions + .18, frame.rmse, .36, label="RMSE")
    ax.set_xticks(positions, frame.validation_well.astype(str))
    ylabel = f"Error ({target_unit})" if target_unit else "Error"
    ax.set(ylabel=ylabel, title="Leave-one-development-well-out validation")
    ax.legend(); ax.grid(axis="y", alpha=.2)
    return finish_style(figure, style)


def scatter_figure(frame, well=None, style=None, source_label="Evaluation", *, target_name="Pressure", target_unit="MPa", non_negative=None):
    style = style or FigureStyle()
    selected = frame if well is None else frame.loc[frame.well.astype(str) == str(well)]
    pairs = paired_points(selected, non_negative=non_negative)
    figure = figure_shell(style); ax = figure.subplots()
    if not pairs.empty:
        groups = list(pairs.groupby("well", sort=False)) if "well" in pairs else [("Points", pairs)]
        for i, (name, group) in enumerate(groups):
            ax.scatter(group.Pp, group.Pp_pred, s=style.point_size, alpha=style.alpha, color=PALETTE[i % len(PALETTE)],
                       edgecolors="none", label=str(name), rasterized=True)
        # Match axis ranges to make bias visible without adding a reference line.
        low = float(min(pairs.Pp.min(), pairs.Pp_pred.min())); high = float(max(pairs.Pp.max(), pairs.Pp_pred.max()))
        pad = max((high - low) * .06, .05 if abs(high - low) < 5 else .5); ax.set_xlim(low - pad, high + pad); ax.set_ylim(low - pad, high + pad)
        ax.set_aspect("equal", adjustable="box")
        result = metrics(pairs.Pp, pairs.Pp_pred)
        r2 = f"{result['r2']:.3f}" if result["r2"] is not None else "N/A"
        ax.text(.97, .05, f"R² = {r2}\nn = {result['count']:,}", transform=ax.transAxes, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="#dbe3e8", alpha=.94))
        if len(groups) > 1: ax.legend(loc="upper left", ncol=min(3, len(groups)), markerscale=1.5)
    else:
        ax.text(.5, .5, "No valid reference/prediction pairs", ha="center", va="center", transform=ax.transAxes)
    t_lower = "pressure" if target_name == "Pressure" else str(target_name)
    unit_sfx = f" ({target_unit})" if target_unit else ""
    ax.set(xlabel=f"Reference {t_lower}{unit_sfx}", ylabel=f"Predicted {t_lower}{unit_sfx}", title="Prediction vs reference" + (f" · {well}" if well else ""))
    figure.supxlabel(source_label)
    return finish_style(figure, style)


def export_figure(figure, path, style=None):
    style = (style or FigureStyle()).validate()
    size = figure.get_size_inches().copy()
    try:
        figure.set_size_inches(style.width_cm / 2.54, style.height_cm / 2.54, forward=False)
        with rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
            figure.savefig(path, dpi=style.dpi, facecolor="white")
    finally:
        figure.set_size_inches(size, forward=False)


def seismic_figure(section, limits, *, figure=None, cmap="viridis", xlim=None, ylim=None, overlay=None, overlay_color="#e35050", overlay_name="Horizon", well=None, well_label="", well_width=3,style=None,overlays=None):
    if figure is None: figure = Figure(figsize=(8, 5), layout="constrained")
    else: figure.clear()
    ax = figure.subplots()
    def edges(values):
        values = np.asarray(values, dtype=float)
        if len(values) == 1: return np.array([values[0] - .5, values[0] + .5])
        return np.r_[values[0] - (values[1] - values[0]) / 2, (values[:-1] + values[1:]) / 2, values[-1] + (values[-1] - values[-2]) / 2]
    low, high = limits
    if low == high: low, high = low - max(1., abs(low) * .01), high + max(1., abs(high) * .01)
    ax.set_facecolor("#eeeeee")
    image = ax.pcolormesh(edges(section.x), edges(section.y), np.ma.masked_invalid(section.values), shading="flat", cmap=cmap, vmin=low, vmax=high)
    if section.invert_y: ax.invert_yaxis()
    ax.set(xlabel=section.xlabel, ylabel=section.ylabel, title=section.title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if section.ylabel == "Inline": ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.ticklabel_format(useOffset=False, style="plain")
    if xlim is not None: ax.set_xlim(*xlim)
    if ylim is not None: ax.set_ylim(*(tuple(reversed(ylim)) if section.invert_y else ylim))
    if overlays is not None:
        for layer in overlays:
            times=layer['time']
            if len(times)==len(section.x) and np.isfinite(times).any():
                ax.plot(section.x,times,color=layer['color'],linewidth=layer['width'],label=layer['label'])
        if ax.lines:ax.legend(loc='upper right',framealpha=.85)
    elif overlay is not None and len(overlay) == len(section.x) and np.isfinite(overlay).any():
        ax.plot(section.x, overlay, color=overlay_color, linewidth=1.6, marker=".", markersize=2.5, label=overlay_name)
        ax.legend(loc="upper right", framealpha=.85)
    if well and np.isfinite(well['center']).any():
        center, time = well['center'], well['time']
        combined = np.r_[well['curve'],well['seismic']]; finite = combined[np.isfinite(combined)]
        ax.plot(center,time,color='#17212b',linewidth=.8,linestyle='--',label=well_label+' trajectory')
        if len(finite):
            low_curve, high_curve = finite.min(), finite.max(); span = high_curve-low_curve or 1
            ax.plot(center+well_width*(well['curve']-low_curve)/span,time,color='#fff9bf',linewidth=2.5)
            ax.plot(center+well_width*(well['curve']-low_curve)/span,time,color='#d92344',linewidth=1.2,
                    label=f'{well_label} [{low_curve:.3g}, {high_curve:.3g}]')
            if np.isfinite(well['seismic']).any():
                ax.plot(center+well_width*(well['seismic']-low_curve)/span,time,color='#00d4ed',linewidth=1.3,label='Seismic pressure at well (MPa)')
        ax.legend(loc='upper right',framealpha=.9,fontsize=8)
    figure.colorbar(image, ax=ax, label="Pressure (MPa)")
    if not np.isfinite(section.values).any():
        ax.text(.5, .5, "No valid points on this slice", ha="center", va="center", transform=ax.transAxes)
    style=style or FigureStyle(grid=False)
    ax.set_axisbelow(False)
    if style.grid:ax.grid(True,color='#d6e1e8',linewidth=.5,alpha=.55)
    else:ax.grid(False)
    return apply_typography(figure,style,title_axes=[ax])


def save_figure(figure, path, dpi=300):
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=max(int(dpi), 300), facecolor="white")
    figure.clear()
