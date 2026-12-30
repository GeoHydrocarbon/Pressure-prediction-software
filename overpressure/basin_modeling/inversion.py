"""Constrained 1D thermal history & erosion inversion engine from measured Ro and BHT.

Pure Python (NumPy + SciPy), zero Qt dependencies, supporting three industrial calibration modes:
1. ``paleo_hf``: Fixed erosion -> invert paleo heat flow (paleo scaling, all scaling, selected nodes, or rifting beta).
2. ``erosion``: Fixed thermal history -> invert thickness of selected erosion event(s).
3. ``joint_bht_ro``: Joint BHT + Ro calibration -> lock present-day 0 Ma heat flow from BHT, then invert
   paleo heat flow (scaling / nodes / rifting beta) or erosion thickness from measured Ro.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .service import build_model_config, estimate_present_hf_from_bht
from .solver import BasinSimulationResult, run_1d_basin_model


class InversionCancelledError(RuntimeError):
    """Raised when the user cancels a running inversion."""


def _compute_calibration_metrics(
    result: BasinSimulationResult,
    obs_ro_tvd: np.ndarray,
    obs_ro_val: np.ndarray,
    obs_bht_tvd: np.ndarray,
    obs_bht_temp: np.ndarray,
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {
        "ro_count": int(len(obs_ro_tvd)),
        "ro_rmse": None,
        "ro_mae": None,
        "ro_bias": None,
        "ro_log_rmse": None,
        "bht_count": int(len(obs_bht_tvd)),
        "bht_rmse": None,
        "bht_mae": None,
        "bht_bias": None,
    }
    if len(obs_ro_tvd) > 0 and len(result.present_depth_m) >= 2:
        sim_ro = np.interp(obs_ro_tvd, result.present_depth_m, result.present_ro)
        diff = sim_ro - obs_ro_val
        metrics["ro_rmse"] = float(np.sqrt(np.mean(diff**2)))
        metrics["ro_mae"] = float(np.mean(np.abs(diff)))
        metrics["ro_bias"] = float(np.mean(diff))
        log_diff = np.log(np.clip(sim_ro, 0.05, None)) - np.log(np.clip(obs_ro_val, 0.05, None))
        metrics["ro_log_rmse"] = float(np.sqrt(np.mean(log_diff**2)))
    if len(obs_bht_tvd) > 0 and len(result.present_depth_m) >= 2:
        sim_t = np.interp(obs_bht_tvd, result.present_depth_m, result.present_temp_c)
        diff_t = sim_t - obs_bht_temp
        metrics["bht_rmse"] = float(np.sqrt(np.mean(diff_t**2)))
        metrics["bht_mae"] = float(np.mean(np.abs(diff_t)))
        metrics["bht_bias"] = float(np.mean(diff_t))
    return metrics


def _ro_objective(metrics: dict[str, Any], ro_metric: str) -> float:
    key = "ro_log_rmse" if ro_metric == "log_rmse" else "ro_rmse"
    val = metrics.get(key)
    return float(val) if val is not None and np.isfinite(val) else 1e6


def _extract_obs_arrays(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ro_rows = payload.get("observed_ro", [])
    bht_rows = payload.get("observed_bht", [])
    obs_ro_tvd = np.array([float(r["tvd_m"]) for r in ro_rows if r.get("tvd_m") is not None and r.get("ro") is not None], dtype=float)
    obs_ro_val = np.array([float(r["ro"]) for r in ro_rows if r.get("tvd_m") is not None and r.get("ro") is not None], dtype=float)
    obs_bht_tvd = np.array([float(r["tvd_m"]) for r in bht_rows if r.get("tvd_m") is not None and r.get("temp_c") is not None], dtype=float)
    obs_bht_temp = np.array([float(r["temp_c"]) for r in bht_rows if r.get("tvd_m") is not None and r.get("temp_c") is not None], dtype=float)
    return obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp


def _ensure_sorted_hf_rows(payload: dict[str, Any]) -> list[dict[str, float]]:
    rows = [
        {"age_ma": float(r["age_ma"]), "heat_flow_mw_m2": float(r["heat_flow_mw_m2"])}
        for r in (payload.get("heat_flow_history") or [])
        if r.get("age_ma") is not None and r.get("heat_flow_mw_m2") is not None
    ]
    rows.sort(key=lambda item: item["age_ma"])
    if not rows:
        rows = [{"age_ma": 0.0, "heat_flow_mw_m2": 50.0}, {"age_ma": 50.0, "heat_flow_mw_m2": 65.0}]
    return rows


def _set_present_hf_in_payload(payload: dict[str, Any], q0_mw: float) -> None:
    """Set 0 Ma present-day heat flow across HF table / rifting base_hf."""
    rows = _ensure_sorted_hf_rows(payload)
    if rows and abs(rows[0]["age_ma"]) <= 0.15:
        rows[0]["heat_flow_mw_m2"] = round(float(q0_mw), 3)
    else:
        rows.insert(0, {"age_ma": 0.0, "heat_flow_mw_m2": round(float(q0_mw), 3)})
    payload["heat_flow_history"] = rows
    opts = payload.setdefault("options", {})
    if str(opts.get("thermal_model", "transient")).lower() == "rifting":
        eps = payload.get("rifting_episodes") or []
        for ep in eps:
            ep["present_hf_mw_m2"] = round(float(q0_mw), 3)
            ep["base_hf_mw_m2"] = round(float(q0_mw), 3)


def _get_present_hf_from_payload(payload: dict[str, Any]) -> float:
    opts = payload.get("options") or {}
    if str(opts.get("thermal_model", "transient")).lower() == "rifting":
        eps = payload.get("rifting_episodes") or []
        if eps and isinstance(eps[0], dict):
            val = eps[0].get("present_hf_mw_m2", eps[0].get("base_hf_mw_m2"))
            if val is not None:
                return float(val)
    rows = _ensure_sorted_hf_rows(payload)
    return float(rows[0]["heat_flow_mw_m2"])


def _apply_candidate_to_payload(
    base_payload: dict[str, Any],
    strategy: str,
    x: np.ndarray,
    *,
    selected_hf_ages: list[float],
    rifting_episode_index: int,
    erosion_event_names: list[str],
) -> dict[str, Any]:
    cand = deepcopy(base_payload)
    if strategy in ("scale_paleo", "scale_all"):
        scale = float(x[0])
        rows = _ensure_sorted_hf_rows(cand)
        for r in rows:
            if strategy == "scale_all" or float(r["age_ma"]) > 0.15:
                r["heat_flow_mw_m2"] = round(float(np.clip(r["heat_flow_mw_m2"] * scale, 15.0, 220.0)), 3)
        cand["heat_flow_history"] = rows
        # If thermal_model was gradient, switch to transient so HF table takes effect
        if str(cand.get("options", {}).get("thermal_model", "transient")).lower() == "gradient":
            cand.setdefault("options", {})["thermal_model"] = "transient"
        return cand

    if strategy == "selected_nodes":
        rows = _ensure_sorted_hf_rows(cand)
        for target_age, val in zip(selected_hf_ages, x):
            idx = min(range(len(rows)), key=lambda i: abs(rows[i]["age_ma"] - target_age))
            rows[idx]["heat_flow_mw_m2"] = round(float(np.clip(val, 15.0, 220.0)), 3)
        cand["heat_flow_history"] = rows
        if str(cand.get("options", {}).get("thermal_model", "transient")).lower() == "gradient":
            cand.setdefault("options", {})["thermal_model"] = "transient"
        return cand

    if strategy == "rifting_beta":
        cand.setdefault("options", {})["thermal_model"] = "rifting"
        eps = cand.get("rifting_episodes") or []
        if not eps:
            raise ValueError("当前井未配置裂谷热流幕次（rifting_episodes），请先在「热流史/SWIT」中添加裂谷幕次。")
        ep_i = min(max(int(rifting_episode_index), 0), len(eps) - 1)
        eps[ep_i]["beta"] = round(float(np.clip(x[0], 1.01, 5.0)), 4)
        cand["rifting_episodes"] = eps
        return cand

    if strategy == "erosion":
        events = cand.get("events", [])
        name_to_val = {nm: float(np.clip(v, 0.0, 6000.0)) for nm, v in zip(erosion_event_names, x)}
        for ev in events:
            if str(ev.get("event_type", "F")).upper() == "E" and str(ev.get("name", "")) in name_to_val:
                ev["eroded_thick_m"] = round(name_to_val[str(ev["name"])], 2)
        return cand

    raise ValueError(f"不支持的反演策略：{strategy}")


def _extract_param_vector_and_meta(
    payload: dict[str, Any],
    strategy: str,
    *,
    selected_hf_ages: list[float],
    rifting_episode_index: int,
    erosion_event_names: list[str],
    bounds_cfg: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[str, str]]]:
    """Return (initial_x, bounds_list, [(display_name, unit), ...])."""
    if strategy == "scale_paleo":
        lo, hi = bounds_cfg.get("scale_bounds", (0.5, 2.2))
        return np.array([1.0], dtype=float), [(float(lo), float(hi))], [("古热流缩放系数 (t > 0 Ma)", "倍")]

    if strategy == "scale_all":
        lo, hi = bounds_cfg.get("scale_bounds", (0.5, 2.2))
        return np.array([1.0], dtype=float), [(float(lo), float(hi))], [("全时段热流缩放系数", "倍")]

    if strategy == "selected_nodes":
        rows = _ensure_sorted_hf_rows(payload)
        if not selected_hf_ages:
            selected_hf_ages = [r["age_ma"] for r in rows if r["age_ma"] > 0.15][:1] or [rows[-1]["age_ma"]]
        lo, hi = bounds_cfg.get("hf_bounds", (25.0, 140.0))
        x0, bnds, meta = [], [], []
        for age in selected_hf_ages:
            idx = min(range(len(rows)), key=lambda i: abs(rows[i]["age_ma"] - age))
            r = rows[idx]
            x0.append(float(np.clip(r["heat_flow_mw_m2"], lo, hi)))
            bnds.append((float(lo), float(hi)))
            meta.append((f"热流节点 @ {r['age_ma']:g} Ma", "mW/m²"))
        return np.array(x0, dtype=float), bnds, meta

    if strategy == "rifting_beta":
        eps = payload.get("rifting_episodes") or []
        if not eps:
            raise ValueError("当前井未配置裂谷幕次，无法反演裂谷拉伸因子 β。")
        ep_i = min(max(int(rifting_episode_index), 0), len(eps) - 1)
        ep = eps[ep_i]
        lo, hi = bounds_cfg.get("beta_bounds", (1.05, 4.0))
        x0_val = float(np.clip(float(ep.get("beta", 1.5)), lo, hi))
        lbl = f"裂谷拉伸因子 β ({ep.get('rift_start_ma', 0):g}–{ep.get('rift_end_ma', 0):g} Ma)"
        return np.array([x0_val], dtype=float), [(float(lo), float(hi))], [(lbl, "无量纲")]

    if strategy == "erosion":
        erosion_events = [
            ev for ev in payload.get("events", [])
            if str(ev.get("event_type", "F")).upper() == "E"
        ]
        if not erosion_events:
            raise ValueError("当前井地层表中没有剥蚀事件 (Type=E)，无法反演剥蚀厚度。")
        chosen = [nm for nm in erosion_event_names if any(str(ev.get("name", "")) == nm for ev in erosion_events)]
        if not chosen:
            chosen = [str(erosion_events[0]["name"])]
        lo, hi = bounds_cfg.get("erosion_bounds", (0.0, 3000.0))
        x0, bnds, meta = [], [], []
        for nm in chosen:
            ev = next(e for e in erosion_events if str(e.get("name", "")) == nm)
            cur = float(ev.get("eroded_thick_m") or 0.0)
            x0.append(float(np.clip(cur, lo, hi)))
            bnds.append((float(lo), float(hi)))
            meta.append((f"剥蚀事件 {nm} 厚度", "m"))
        return np.array(x0, dtype=float), bnds, meta

    raise ValueError(f"未知反演策略：{strategy}")


def run_basin_inversion(
    payload: dict[str, Any],
    spec: dict[str, Any],
    *,
    progress_cb: Callable[[int, str], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run constrained thermal/erosion inversion and return before/after results, trace, and updated payload."""
    def _emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(int(pct), str(msg))

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InversionCancelledError("反演已由用户取消。")

    mode = str(spec.get("mode", "paleo_hf")).lower()
    ro_metric = str(spec.get("ro_metric", "rmse")).lower()
    coarse_dt = float(spec.get("coarse_dt_ma", 1.0))
    selected_hf_ages = [float(a) for a in (spec.get("selected_hf_ages") or [])]
    rifting_episode_index = int(spec.get("rifting_episode_index", 0))
    erosion_event_names = [str(n) for n in (spec.get("erosion_event_names") or [])]
    bounds_cfg = {
        "scale_bounds": tuple(spec.get("scale_bounds", (0.5, 2.2))),
        "hf_bounds": tuple(spec.get("hf_bounds", (25.0, 140.0))),
        "beta_bounds": tuple(spec.get("beta_bounds", (1.05, 4.0))),
        "erosion_bounds": tuple(spec.get("erosion_bounds", (0.0, 3000.0))),
    }

    obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp = _extract_obs_arrays(payload)
    if len(obs_ro_tvd) == 0:
        raise ValueError("当前井缺少实测 Ro 数据，无法执行基于 Ro 的反演标定。")

    if mode == "joint_bht_ro" and len(obs_bht_tvd) == 0:
        raise ValueError("联合反演模式需要实测地温 BHT 数据；若仅有实测 Ro，请选择模式 1（反演古热流）或模式 2（反演剥蚀厚度）。")

    if mode == "paleo_hf":
        strategy = str(spec.get("hf_strategy", "scale_paleo")).lower()
    elif mode == "erosion":
        strategy = "erosion"
    elif mode == "joint_bht_ro":
        strategy = str(spec.get("joint_secondary", "scale_paleo")).lower()
    else:
        raise ValueError(f"不支持的反演模式：{mode}")

    _check_cancel()
    _emit(4, "正在执行反演前基准正演模拟…")
    orig_payload = deepcopy(payload)
    cfg_before, _, _, _ = build_model_config(orig_payload)
    warm_scales: dict[int, float] = {}
    before_result = run_1d_basin_model(cfg_before, out_scales=warm_scales)
    before_metrics = _compute_calibration_metrics(before_result, obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp)

    working_payload = deepcopy(orig_payload)
    param_changes: list[dict[str, Any]] = []

    # Stage 1 for Joint BHT + Ro mode: lock present-day 0 Ma heat flow from BHT using actual forward model
    old_q0 = _get_present_hf_from_payload(working_payload)
    orig_dt = float(working_payload.get("options", {}).get("max_dt_ma", 0.5))
    eval_dt = max(orig_dt, coarse_dt)

    def _fit_present_hf_to_bht(base_pl: dict[str, Any], maxiter: int = 10) -> float:
        try:
            ss_res = estimate_present_hf_from_bht(base_pl)
            q_anchor = float(ss_res["present_heat_flow_mw_m2"])
        except Exception:
            q_anchor = _get_present_hf_from_payload(base_pl)
        lo_q = max(15.0, q_anchor - 18.0)
        hi_q = min(180.0, q_anchor + 25.0)

        def bht_obj(q_val: float) -> float:
            _check_cancel()
            cand_q = deepcopy(base_pl)
            _set_present_hf_in_payload(cand_q, float(q_val))
            cand_q.setdefault("options", {})["max_dt_ma"] = eval_dt
            try:
                cfg_q, _, _, _ = build_model_config(cand_q)
                if getattr(cfg_q, "guo_overpressure", None) is not None:
                    cfg_q.guo_overpressure.enabled = False
                res_q = run_1d_basin_model(cfg_q, initial_scales=warm_scales)
                m_q = _compute_calibration_metrics(res_q, obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp)
                return float(m_q["bht_rmse"]) if m_q.get("bht_rmse") is not None else 1e6
            except Exception:
                return 1e6

        opt_q = minimize_scalar(bht_obj, bounds=(lo_q, hi_q), method="bounded", options={"xatol": 0.15, "maxiter": maxiter})
        return float(opt_q.x)

    if mode == "joint_bht_ro":
        _check_cancel()
        _emit(12, "阶段 1/2：根据实测 BHT 反算现今 0 Ma 基底热流…")
        best_q0 = _fit_present_hf_to_bht(working_payload, maxiter=10)
        _set_present_hf_in_payload(working_payload, best_q0)

    # Prepare Stage 2 optimization
    x0, bnds, param_meta = _extract_param_vector_and_meta(
        working_payload,
        strategy,
        selected_hf_ages=selected_hf_ages,
        rifting_episode_index=rifting_episode_index,
        erosion_event_names=erosion_event_names,
        bounds_cfg=bounds_cfg,
    )
    if strategy == "selected_nodes" and not selected_hf_ages:
        rows_tmp = _ensure_sorted_hf_rows(working_payload)
        selected_hf_ages = [r["age_ma"] for r in rows_tmp if r["age_ma"] > 0.15][:1] or [rows_tmp[-1]["age_ma"]]
    if strategy == "erosion" and not erosion_event_names:
        erosion_events = [e for e in working_payload.get("events", []) if str(e.get("event_type", "F")).upper() == "E"]
        erosion_event_names = [str(erosion_events[0]["name"])]

    eval_count = 0
    trace: list[dict[str, float]] = []

    def evaluate(vec: np.ndarray) -> float:
        nonlocal eval_count
        _check_cancel()
        eval_count += 1
        cand = _apply_candidate_to_payload(
            working_payload,
            strategy,
            vec,
            selected_hf_ages=selected_hf_ages,
            rifting_episode_index=rifting_episode_index,
            erosion_event_names=erosion_event_names,
        )
        cand.setdefault("options", {})["max_dt_ma"] = eval_dt
        try:
            cfg_c, _, _, _ = build_model_config(cand)
            if getattr(cfg_c, "guo_overpressure", None) is not None:
                cfg_c.guo_overpressure.enabled = False
            res_c = run_1d_basin_model(cfg_c, initial_scales=warm_scales)
            m_c = _compute_calibration_metrics(res_c, obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp)
            obj = _ro_objective(m_c, ro_metric)
        except Exception:
            obj = 1e6
            m_c = {"ro_rmse": None, "bht_rmse": None}
        trace.append({
            "eval": float(eval_count),
            "x0": float(vec[0]),
            "objective": float(obj),
            "ro_rmse": float(m_c["ro_rmse"]) if m_c.get("ro_rmse") is not None else float("nan"),
        })
        pct = min(88, 22 + int(eval_count * 2.2))
        _emit(pct, f"正在寻优（第 {eval_count} 次正演，当前 Ro 目标误差 = {obj:.4f}）…")
        return obj

    if len(x0) == 1:
        lo, hi = bnds[0]
        # 1. Coarse 7-point scan across bounds (captures full 1D objective landscape & prevents local traps)
        scan_xs = np.linspace(lo, hi, 7)
        scan_vals = [evaluate(np.array([float(v)])) for v in scan_xs]
        best_i = int(np.argmin(scan_vals))
        bracket_lo = float(scan_xs[max(0, best_i - 1)])
        bracket_hi = float(scan_xs[min(len(scan_xs) - 1, best_i + 1)])
        if bracket_hi <= bracket_lo:
            bracket_lo, bracket_hi = lo, hi

        # 2. Bounded Brent refinement around best bracket
        xatol = 0.004 if strategy in ("scale_paleo", "scale_all", "rifting_beta") else (0.15 if strategy == "selected_nodes" else 3.0)
        opt = minimize_scalar(
            lambda val: evaluate(np.array([float(val)])),
            bounds=(bracket_lo, bracket_hi),
            method="bounded",
            options={"xatol": xatol, "maxiter": 16},
        )
        best_x = np.array([float(opt.x)], dtype=float)
        if float(opt.fun) > float(scan_vals[best_i]):
            best_x = np.array([float(scan_xs[best_i])], dtype=float)
    else:
        opt = minimize(
            lambda v: evaluate(np.clip(np.asarray(v, dtype=float), [b[0] for b in bnds], [b[1] for b in bnds])),
            x0=x0,
            method="Powell",
            bounds=bnds,
            options={"maxiter": 25, "ftol": 1e-4, "xtol": 1e-3},
        )
        best_x = np.clip(np.asarray(opt.x, dtype=float), [b[0] for b in bnds], [b[1] for b in bnds])

    _check_cancel()
    updated_payload = _apply_candidate_to_payload(
        working_payload,
        strategy,
        best_x,
        selected_hf_ages=selected_hf_ages,
        rifting_episode_index=rifting_episode_index,
        erosion_event_names=erosion_event_names,
    )
    if mode == "joint_bht_ro":
        _emit(90, "正在微调 0 Ma 现今热流以补偿瞬态热滞后…")
        final_q0 = _fit_present_hf_to_bht(updated_payload, maxiter=7)
        _set_present_hf_in_payload(updated_payload, final_q0)
        param_changes.append({
            "name": "0 Ma 现今基底热流 (BHT 锁定)",
            "unit": "mW/m²",
            "before": round(old_q0, 2),
            "after": round(final_q0, 2),
            "delta": round(final_q0 - old_q0, 2),
        })

    _emit(94, "正在以精细时间步长复核反演最优解…")
    updated_payload.setdefault("options", {})["max_dt_ma"] = orig_dt
    cfg_after, _, _, _ = build_model_config(updated_payload)
    after_result = run_1d_basin_model(cfg_after)
    after_metrics = _compute_calibration_metrics(after_result, obs_ro_tvd, obs_ro_val, obs_bht_tvd, obs_bht_temp)

    # Record parameter changes clearly
    for (p_name, unit), v_before, v_after in zip(param_meta, x0, best_x):
        param_changes.append({
            "name": p_name,
            "unit": unit,
            "before": round(float(v_before), 3),
            "after": round(float(v_after), 3),
            "delta": round(float(v_after - v_before), 3),
        })

    # If scaling paleo HF, also show actual node changes for clarity
    if strategy in ("scale_paleo", "scale_all"):
        b_rows = _ensure_sorted_hf_rows(working_payload)
        a_rows = _ensure_sorted_hf_rows(updated_payload)
        for rb, ra in zip(b_rows, a_rows):
            if abs(ra["heat_flow_mw_m2"] - rb["heat_flow_mw_m2"]) > 1e-3:
                param_changes.append({
                    "name": f"  └ 热流 @ {ra['age_ma']:g} Ma",
                    "unit": "mW/m²",
                    "before": round(rb["heat_flow_mw_m2"], 2),
                    "after": round(ra["heat_flow_mw_m2"], 2),
                    "delta": round(ra["heat_flow_mw_m2"] - rb["heat_flow_mw_m2"], 2),
                })

    mode_cn = {
        "paleo_hf": "模式 1（固定剥蚀 → 反演古热流史）",
        "erosion": "模式 2（固定古热流 → 反演剥蚀厚度）",
        "joint_bht_ro": "模式 3（BHT + Ro 联合约束反演）",
    }.get(mode, mode)
    lines = [
        f"反演模式：{mode_cn}  |  正演评估次数：{eval_count}",
        f"实测 Ro 拟合（{after_metrics['ro_count']} 点）：RMSE {before_metrics['ro_rmse']:.4f}% → {after_metrics['ro_rmse']:.4f}%，"
        f"MAE {before_metrics['ro_mae']:.4f}% → {after_metrics['ro_mae']:.4f}%，偏差 {before_metrics['ro_bias']:+.4f}% → {after_metrics['ro_bias']:+.4f}%",
    ]
    if after_metrics["bht_count"] and after_metrics["bht_rmse"] is not None:
        lines.append(
            f"实测地温 BHT 拟合（{after_metrics['bht_count']} 点）：RMSE {before_metrics['bht_rmse']:.2f} °C → {after_metrics['bht_rmse']:.2f} °C，"
            f"偏差 {before_metrics['bht_bias']:+.2f} °C → {after_metrics['bht_bias']:+.2f} °C"
        )

    _emit(100, "反演计算完成。")
    return {
        "mode": mode,
        "strategy": strategy,
        "ro_metric": ro_metric,
        "eval_count": eval_count,
        "before_payload": orig_payload,
        "updated_payload": updated_payload,
        "before_result": before_result,
        "after_result": after_result,
        "obs_ro_tvd": obs_ro_tvd,
        "obs_ro_val": obs_ro_val,
        "obs_bht_tvd": obs_bht_tvd,
        "obs_bht_temp": obs_bht_temp,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "param_changes": param_changes,
        "param_label": f"{param_meta[0][0]} ({param_meta[0][1]})" if len(param_meta) == 1 else "优化迭代次序",
        "is_1d_param": len(x0) == 1,
        "trace": trace,
        "summary_text": "\n".join(lines),
    }
