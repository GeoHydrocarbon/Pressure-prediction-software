"""Reservoir characterization, fluid substitution, RPT, AVO, and Backus synthetic gather engine.

Pure numerical module (NumPy / SciPy / RockPhyPy) with zero Qt dependencies so it can be
tested and run identically in both the desktop and worker Python environments.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np
import pandas as pd

from ..vendor.rockphypy.AVO import AVO
from ..vendor.rockphypy.BW import BW
from ..vendor.rockphypy.EM import EM
from ..vendor.rockphypy.Fluid import Fluid
from ..vendor.rockphypy.utils import utils


SCENARIO_META = {
    'insitu': ('原位模型 (Model)', '#1e293b', '--'),
    'brine': ('100% 饱水 (Brine)', '#2563eb', '-'),
    'oil': ('含油 (Oil)', '#16a34a', '-'),
    'gas': ('含气 (Gas)', '#dc2626', '-'),
}


def default_fluid_options(scheme: dict[str, Any] | None = None) -> dict[str, float]:
    s = scheme or {}
    return {
        'salinity_ppm': float(s.get('salinity_ppm', 50000.0)),
        'oil_density': float(s.get('oil_density', 0.82)),
        'gas_gravity': float(s.get('gas_gravity', 0.65)),
        'gor': float(s.get('gor', 0.0)),
        'sw_oil': 0.20,
        'sw_gas': 0.20,
    }


def _safe_tp(temperature: np.ndarray, pressure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(temperature, dtype=float)
    p = np.asarray(pressure, dtype=float)
    t_fill = float(np.nanmedian(t)) if np.isfinite(t).any() else 80.0
    p_fill = float(np.nanmedian(p)) if np.isfinite(p).any() else 30.0
    t = np.where(np.isfinite(t), t, t_fill)
    p = np.where(np.isfinite(p), p, p_fill)
    return np.clip(t, 5.0, 300.0), np.clip(p, 0.5, 200.0)


def fluid_endmembers(temperature, pressure, opts: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return (rho_g_cc, K_GPa) for brine, oil, and gas at (T °C, P MPa)."""
    t, p = _safe_tp(np.asarray(temperature, dtype=float), np.asarray(pressure, dtype=float))
    sal = max(0.0, float(opts.get('salinity_ppm', 50000.0))) / 1e6
    oil_den = float(np.clip(opts.get('oil_density', 0.82), 0.55, 1.05))
    gas_g = float(np.clip(opts.get('gas_gravity', 0.65), 0.55, 1.50))
    gor = max(0.0, float(opts.get('gor', 0.0)))
    with np.errstate(all='ignore'):
        rb, kb = BW.rho_K_brine(t, p, sal)
        if gor > 0:
            ro, ko = BW.rho_K_go(p, t, oil_den, gas_g, gor)
        else:
            ro, ko = BW.rho_K_oil(p, t, oil_den)
        rg, kg = BW.rho_K_gas(p, t, gas_g)
    # Clamp rare extreme-PT numerical anomalies to physical lower bounds
    rb = np.clip(np.asarray(rb, dtype=float), 0.85, 1.35)
    kb = np.clip(np.asarray(kb, dtype=float), 1.5, 4.5)
    ro = np.clip(np.asarray(ro, dtype=float), 0.45, 1.05)
    ko = np.clip(np.asarray(ko, dtype=float), 0.25, 3.0)
    rg = np.clip(np.asarray(rg, dtype=float), 0.005, 0.55)
    kg = np.clip(np.asarray(kg, dtype=float), 0.002, 0.80)
    return {'brine': (rb, kb), 'oil': (ro, ko), 'gas': (rg, kg)}


def _mix_fluid(sw: np.ndarray, rho_w, k_w, rho_hc, k_hc) -> tuple[np.ndarray, np.ndarray]:
    sw_c = np.clip(np.asarray(sw, dtype=float), 0.0, 1.0)
    rf = sw_c * rho_w + (1.0 - sw_c) * rho_hc
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_kf = sw_c / k_w + (1.0 - sw_c) / k_hc
        kf = np.where(inv_kf > 0, 1.0 / inv_kf, np.nan)
    return rf, kf


def elastic_derived(vp: np.ndarray, vs: np.ndarray, rho: np.ndarray) -> dict[str, np.ndarray]:
    """Compute standard QI elastic attributes from Vp (m/s), Vs (m/s), rho (g/cc)."""
    vp = np.asarray(vp, dtype=float)
    vs = np.asarray(vs, dtype=float)
    rho = np.asarray(rho, dtype=float)
    valid = np.isfinite(vp) & np.isfinite(vs) & np.isfinite(rho) & (vp > 0) & (vs > 0) & (rho > 0)
    with np.errstate(all='ignore'):
        ip = vp * rho
        is_ = vs * rho
        vpvs = vp / vs
        r2 = vpvs ** 2
        poisson = (r2 - 2.0) / (2.0 * (r2 - 1.0))
        mu = rho * (vs ** 2) * 1e-6       # GPa
        m_mod = rho * (vp ** 2) * 1e-6    # GPa
        lam = m_mod - 2.0 * mu            # GPa
        k_mod = m_mod - (4.0 / 3.0) * mu  # GPa
        lam_rho = lam * rho               # GPa * g/cc
        mu_rho = mu * rho                 # GPa * g/cc
    out = {
        'VP': vp,
        'VS': vs,
        'DEN': rho,
        'IP': ip,
        'IS': is_,
        'VPVS': vpvs,
        'POISSON': poisson,
        'K': k_mod,
        'G': mu,
        'LAMBDA_RHO': lam_rho,
        'MU_RHO': mu_rho,
    }
    return {k: np.where(valid, v, np.nan) for k, v in out.items()}


def _result_table_to_df(result_or_df) -> pd.DataFrame:
    if isinstance(result_or_df, pd.DataFrame):
        return result_or_df.copy()
    if isinstance(result_or_df, dict) and 'table' in result_or_df:
        tbl = result_or_df['table']
        df = pd.DataFrame(tbl['rows'], columns=tbl['columns'])
    elif isinstance(result_or_df, dict) and 'columns' in result_or_df and 'rows' in result_or_df:
        df = pd.DataFrame(result_or_df['rows'], columns=result_or_df['columns'])
    else:
        raise ValueError('无法识别的岩石物理建模结果表')
    for col in df.columns:
        if col != 'qc_reason':
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def compute_fluid_scenarios(
    result_or_df,
    scheme: dict[str, Any] | None = None,
    *,
    fluid_opts: dict[str, float] | None = None,
    z_top: float | None = None,
    z_base: float | None = None,
    reservoir_only: bool = False,
    phi_cutoff: float = 0.0,
) -> dict[str, Any]:
    """Run Gassmann fluid substitution across In-situ, Brine (Sw=1), Oil, and Gas scenarios.

    Uses the calibrated dry rock moduli (K_dry, G_dry, K_matrix, matrix_density) directly when
    present in the well rock-physics result; otherwise falls back to inverting K_dry from Vp/Vs/Den.
    """
    df = _result_table_to_df(result_or_df)
    if 'Depth' not in df.columns or not len(df):
        raise ValueError('建模结果缺少深度列或为空')
    if scheme is None and isinstance(result_or_df, dict):
        scheme = (result_or_df.get('parameters') or {}).get('adopted_scheme') or result_or_df.get('scheme')
    opts = default_fluid_options(scheme)
    if fluid_opts:
        opts.update({k: float(v) for k, v in fluid_opts.items() if v is not None})

    depth = df['Depth'].to_numpy(dtype=float)
    n = len(depth)
    phi = df['phi'].to_numpy(dtype=float) if 'phi' in df.columns else np.full(n, 0.15)
    sw_in = df['sw'].to_numpy(dtype=float) if 'sw' in df.columns else np.ones(n)
    temp = df['temperature'].to_numpy(dtype=float) if 'temperature' in df.columns else np.full(n, 80.0)
    pres = df['pressure'].to_numpy(dtype=float) if 'pressure' in df.columns else np.full(n, 30.0)

    vp_in = df['VP_RP'].to_numpy(dtype=float) if 'VP_RP' in df.columns else df.get('vp', pd.Series(np.nan, index=df.index)).to_numpy(dtype=float)
    vs_in = df['VS_RP'].to_numpy(dtype=float) if 'VS_RP' in df.columns else df.get('vs', pd.Series(np.nan, index=df.index)).to_numpy(dtype=float)
    rho_in = df['DEN_RP'].to_numpy(dtype=float) if 'DEN_RP' in df.columns else df.get('rho', pd.Series(np.nan, index=df.index)).to_numpy(dtype=float)

    ends = fluid_endmembers(temp, pres, opts)
    rb, kb = ends['brine']
    ro, ko = ends['oil']
    rg, kg = ends['gas']

    has_dry = all(c in df.columns and np.isfinite(df[c].to_numpy(dtype=float)).any()
                  for c in ('K_dry', 'G_dry', 'K_matrix', 'matrix_density'))
    if has_dry:
        kd = df['K_dry'].to_numpy(dtype=float)
        gd = df['G_dry'].to_numpy(dtype=float)
        km = df['K_matrix'].to_numpy(dtype=float)
        gm = df['G_matrix'].to_numpy(dtype=float) if 'G_matrix' in df.columns else gd.copy()
        rho_m = df['matrix_density'].to_numpy(dtype=float)
    else:
        # Inverse Gassmann fallback from elastic logs
        km = np.full(n, 36.0)
        gm = np.full(n, 32.0)
        rf_in, kf_in = _mix_fluid(np.where(np.isfinite(sw_in), sw_in, 1.0), rb, kb, ro, ko)
        with np.errstate(all='ignore'):
            gs = rho_in * (vs_in ** 2) * 1e-6
            ks = rho_in * (vp_in ** 2) * 1e-6 - (4.0 / 3.0) * gs
            term = phi * km / kf_in
            kd = (ks * (term + 1.0 - phi) - km) / (term + ks / km - 1.0 - phi)
            gd = gs
            rho_m = np.where(phi < 0.99, (rho_in - phi * rf_in) / np.maximum(1.0 - phi, 1e-6), 2.65)

    # Target substitution mask
    if z_top is None:
        z_top = float(np.nanmin(depth))
    if z_base is None:
        z_base = float(np.nanmax(depth))
    if z_base < z_top:
        z_top, z_base = z_base, z_top
    in_zone = (depth >= z_top) & (depth <= z_base)
    if reservoir_only:
        sub_mask = in_zone & np.isfinite(phi) & (phi >= float(phi_cutoff))
    else:
        sub_mask = np.isfinite(phi) & (phi >= float(phi_cutoff))

    insitu = elastic_derived(vp_in, vs_in, rho_in)

    def _substitute(rf_new: np.ndarray, kf_new: np.ndarray) -> dict[str, np.ndarray]:
        vp_out = vp_in.copy()
        vs_out = vs_in.copy()
        rho_out = rho_in.copy()
        valid = (
            sub_mask
            & np.isfinite(kd) & np.isfinite(gd) & np.isfinite(km) & np.isfinite(rho_m)
            & np.isfinite(kf_new) & np.isfinite(rf_new)
            & (kd > 0) & (gd > 0) & (km > 0) & (kf_new > 0) & (rf_new > 0)
            & (phi >= 0) & (phi < 0.99)
        )
        nz = valid & (phi > 0)
        z0 = valid & (phi == 0)
        ks = np.full(n, np.nan)
        gs = np.full(n, np.nan)
        with np.errstate(all='ignore'):
            if nz.any():
                ks[nz], gs[nz] = Fluid.Gassmann(kd[nz], gd[nz], km[nz], kf_new[nz], phi[nz])
            if z0.any():
                ks[z0] = km[z0]
                gs[z0] = gm[z0]
            rho_s = (1.0 - phi) * rho_m + phi * rf_new
            vp_s, vs_s = utils.V(ks, gs, rho_s)
        good = valid & np.isfinite(vp_s) & np.isfinite(vs_s) & np.isfinite(rho_s) & (vp_s > 0) & (vs_s > 0) & (rho_s > 0)
        vp_out[good] = vp_s[good]
        vs_out[good] = vs_s[good]
        rho_out[good] = rho_s[good]
        return elastic_derived(vp_out, vs_out, rho_out)

    sw_oil = float(np.clip(opts.get('sw_oil', 0.20), 0.0, 1.0))
    sw_gas = float(np.clip(opts.get('sw_gas', 0.20), 0.0, 1.0))
    rf_oil, kf_oil = _mix_fluid(np.full(n, sw_oil), rb, kb, ro, ko)
    rf_gas, kf_gas = _mix_fluid(np.full(n, sw_gas), rb, kb, rg, kg)

    scenarios = {
        'insitu': insitu,
        'brine': _substitute(rb, kb),
        'oil': _substitute(rf_oil, kf_oil),
        'gas': _substitute(rf_gas, kf_gas),
    }

    # Zone summary relative to 100% Brine baseline
    zone_summary: dict[str, dict[str, float]] = {}
    base_s = scenarios['brine']
    zone_valid = in_zone & np.isfinite(base_s['VP']) & np.isfinite(base_s['VS']) & np.isfinite(base_s['DEN'])
    if not zone_valid.any():
        zone_valid = np.isfinite(base_s['VP']) & np.isfinite(base_s['VS']) & np.isfinite(base_s['DEN'])
    for name, sc in scenarios.items():
        m = zone_valid & np.isfinite(sc['VP']) & np.isfinite(sc['VS']) & np.isfinite(sc['DEN'])
        if not m.any():
            zone_summary[name] = {}
            continue
        row: dict[str, float] = {'count': float(int(m.sum()))}
        for attr in ('VP', 'VS', 'DEN', 'IP', 'VPVS', 'POISSON', 'LAMBDA_RHO', 'MU_RHO'):
            val = float(np.nanmean(sc[attr][m]))
            ref = float(np.nanmean(base_s[attr][m]))
            row[attr] = val
            row[f'd{attr}_pct'] = float((val - ref) / abs(ref) * 100.0) if abs(ref) > 1e-12 else 0.0
        zone_summary[name] = row

    vp_obs = df['vp'].to_numpy(dtype=float) if 'vp' in df.columns else np.full(n, np.nan)
    vs_obs = df['vs'].to_numpy(dtype=float) if 'vs' in df.columns else np.full(n, np.nan)
    rho_obs = df['rho'].to_numpy(dtype=float) if 'rho' in df.columns else np.full(n, np.nan)
    measured = {
        'VP': vp_obs,
        'VS': vs_obs,
        'DEN': rho_obs,
        'IP': np.where(np.isfinite(vp_obs) & np.isfinite(rho_obs), vp_obs * rho_obs, np.nan),
        'VPVS': np.where(np.isfinite(vp_obs) & np.isfinite(vs_obs) & (vs_obs > 0), vp_obs / vs_obs, np.nan),
    }

    return {
        'depth': depth,
        'phi': phi,
        'sw': sw_in,
        'temperature': temp,
        'pressure': pres,
        'z_top': float(z_top),
        'z_base': float(z_base),
        'in_zone': in_zone,
        'fluid_opts': opts,
        'scenarios': scenarios,
        'measured': measured,
        'zone_summary': zone_summary,
        'source_df': df,
    }


def _dry_moduli_scalar(km: float, gm: float, phi: float, scheme: dict[str, Any]) -> tuple[float, float]:
    dry_model = scheme.get('dry_model', 'dual_dem')
    params = scheme.get('parameters', {})
    if phi <= 1e-9:
        return float(km), float(gm)
    if dry_model == 'cripor':
        pc = float(params.get('critical_porosity', 0.4))
        if phi >= pc:
            return np.nan, np.nan
        kd, gd = EM.cripor(km, gm, phi, pc)
        return float(kd), float(gd)

    def _dem(k, g, alpha, p):
        if p <= 1e-9:
            return float(k), float(g)
        kk, gg, _ = EM.Berryman_DEM(float(k), float(g), 0.0, 0.0, float(alpha), float(p))
        return float(kk[-1]), float(gg[-1])

    if dry_model == 'single_dem':
        return _dem(km, gm, float(params.get('alpha_hard', 0.15)), phi)
    soft_frac = float(params.get('soft_fraction', 0.15))
    a_hard = float(params.get('alpha_hard', 0.15))
    a_soft = float(params.get('alpha_soft', 0.01))
    soft = phi * soft_frac
    hard = phi - soft
    if scheme.get('dem_order', 'hard_then_soft') == 'hard_then_soft':
        k1, g1 = _dem(km, gm, a_hard, hard / max(1.0 - soft, 1e-6))
        return _dem(k1, g1, a_soft, soft)
    k1, g1 = _dem(km, gm, a_soft, soft / max(1.0 - hard, 1e-6))
    return _dem(k1, g1, a_hard, hard)


def build_rpt_grid(
    scheme: dict[str, Any] | None,
    *,
    temperature: float = 80.0,
    pressure: float = 30.0,
    fluid_opts: dict[str, float] | None = None,
    phi_range: tuple[float, float] = (0.02, 0.36),
    hc_fluid: str = 'gas',
    clay_fraction_sand: float = 0.10,
    clay_fraction_shale: float = 0.70,
) -> dict[str, Any]:
    """Build Rock Physics Template (RPT) mesh curves in both Ip-Vp/Vs and λρ-μρ space.

    Returns porosity compaction curves (clean sand brine, shale brine, hydrocarbon-bearing sand)
    and iso-porosity Sw saturation lines using the calibrated dry-frame model + Batzle-Wang fluids.
    """
    from .well_model import default_scheme

    s = deepcopy(scheme) if scheme else default_scheme()
    opts = default_fluid_options(s)
    if fluid_opts:
        opts.update({k: float(v) for k, v in fluid_opts.items() if v is not None})
    ends = fluid_endmembers(np.array([temperature]), np.array([pressure]), opts)
    rb, kb = float(ends['brine'][0][0]), float(ends['brine'][1][0])
    rhc, khc = float(ends[hc_fluid][0][0]), float(ends[hc_fluid][1][0])

    # Identify stiff mineral & clay/soft mineral from scheme (with Quartz/Clay defaults)
    minerals = list(s.get('minerals') or [])
    if len(minerals) >= 2:
        sorted_m = sorted(minerals, key=lambda m: float(m.get('G', 0.0)), reverse=True)
        stiff_m = sorted_m[0]
        clay_m = sorted_m[-1]
    elif len(minerals) == 1:
        stiff_m = minerals[0]
        clay_m = dict(name='黏土', K=21.0, G=7.0, density=2.60)
    else:
        stiff_m = dict(name='石英', K=37.0, G=44.0, density=2.65)
        clay_m = dict(name='黏土', K=21.0, G=7.0, density=2.60)

    mix_idx = dict(voigt=0, reuss=1, hill=2).get(s.get('mixing', 'hill'), 2)

    def _matrix_props(v_clay: float) -> tuple[float, float, float]:
        vc = float(np.clip(v_clay, 0.0, 1.0))
        vols = np.array([[1.0 - vc, vc]])
        km = float(EM.VRH(vols, np.array([float(stiff_m['K']), float(clay_m['K'])]))[mix_idx][0])
        gm = float(EM.VRH(vols, np.array([float(stiff_m['G']), float(clay_m['G'])]))[mix_idx][0])
        rm = (1.0 - vc) * float(stiff_m['density']) + vc * float(clay_m['density'])
        return km, gm, rm

    def _eval_curve(v_clay: float, phi_arr: np.ndarray, sw_arr: np.ndarray) -> dict[str, np.ndarray]:
        km, gm, rm = _matrix_props(v_clay)
        vp = np.full(len(phi_arr), np.nan)
        vs = np.full(len(phi_arr), np.nan)
        den = np.full(len(phi_arr), np.nan)
        for i, (ph, sw_v) in enumerate(zip(phi_arr, sw_arr)):
            kd, gd = _dry_moduli_scalar(km, gm, float(ph), s)
            if not (np.isfinite(kd) and np.isfinite(gd) and kd > 0 and gd > 0):
                continue
            rf, kf = _mix_fluid(np.array([sw_v]), rb, kb, rhc, khc)
            rf_v, kf_v = float(rf[0]), float(kf[0])
            if ph <= 1e-9:
                ks, gs = km, gm
            else:
                ks, gs = Fluid.Gassmann(kd, gd, km, kf_v, float(ph))
            r_tot = (1.0 - ph) * rm + ph * rf_v
            vpi, vsi = utils.V(ks, gs, r_tot)
            if np.isfinite(vpi) and np.isfinite(vsi) and vpi > 0 and vsi > 0:
                vp[i], vs[i], den[i] = float(vpi), float(vsi), float(r_tot)
        out = elastic_derived(vp, vs, den)
        out['phi'] = np.asarray(phi_arr, dtype=float)
        out['sw'] = np.asarray(sw_arr, dtype=float)
        return out

    phi_lo, phi_hi = float(phi_range[0]), float(phi_range[1])
    if s.get('dry_model') == 'cripor':
        phi_hi = min(phi_hi, float(s.get('parameters', {}).get('critical_porosity', 0.4)) - 0.02)
    phi_grid = np.linspace(max(0.01, phi_lo), max(phi_lo + 0.04, phi_hi), 25)
    sw_hc = float(opts.get('sw_gas' if hc_fluid == 'gas' else 'sw_oil', 0.20))

    sand_brine = _eval_curve(clay_fraction_sand, phi_grid, np.ones_like(phi_grid))
    shale_brine = _eval_curve(clay_fraction_shale, phi_grid, np.ones_like(phi_grid))
    sand_hc = _eval_curve(clay_fraction_sand, phi_grid, np.full_like(phi_grid, sw_hc))

    iso_phis = [p for p in (0.08, 0.14, 0.20, 0.26, 0.32) if phi_lo <= p <= phi_hi]
    if not iso_phis:
        iso_phis = list(np.linspace(phi_lo, phi_hi, 4))
    sw_sweep = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.05])
    iso_phi_lines = []
    for p_val in iso_phis:
        curve = _eval_curve(clay_fraction_sand, np.full_like(sw_sweep, p_val), sw_sweep)
        curve['label'] = f'φ={p_val:.0%}'
        iso_phi_lines.append(curve)

    return {
        'hc_fluid': hc_fluid,
        'sw_hc': sw_hc,
        'stiff_name': str(stiff_m.get('name', '石英')),
        'clay_name': str(clay_m.get('name', '黏土')),
        'sand_brine': sand_brine,
        'shale_brine': shale_brine,
        'sand_hc': sand_hc,
        'iso_phi_lines': iso_phi_lines,
    }


def _kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.zeros_like(grid)
    std = float(np.std(x, ddof=1))
    iqr = float(np.subtract(*np.percentile(x, [75, 25])))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    if sigma <= 1e-12:
        sigma = max(abs(float(np.mean(x))) * 0.02, 1e-6)
    bw = max(0.9 * sigma * (len(x) ** (-0.2)), 1e-6)
    diff = (grid[:, None] - x[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    return dens


def compute_attribute_separation(fluid_result: dict[str, Any], attr: str = 'VPVS') -> dict[str, Any]:
    """Compute 1D PDFs and pairwise overlap/separation metrics across fluid scenarios in the target zone."""
    mask = np.asarray(fluid_result['in_zone'], dtype=bool)
    scenarios = fluid_result['scenarios']
    samples: dict[str, np.ndarray] = {}
    all_vals = []
    for key in ('brine', 'oil', 'gas'):
        arr = scenarios[key].get(attr)
        if arr is None:
            continue
        vals = arr[mask] if mask.any() else arr
        vals = vals[np.isfinite(vals)]
        if len(vals):
            samples[key] = vals
            all_vals.append(vals)
    if not all_vals:
        return {'attr': attr, 'grid': np.array([]), 'pdfs': {}, 'overlap_brine_gas': np.nan, 'overlap_brine_oil': np.nan}
    concat = np.concatenate(all_vals)
    lo, hi = float(np.percentile(concat, 1)), float(np.percentile(concat, 99))
    span = max(hi - lo, abs(lo) * 0.05, 1e-4)
    grid = np.linspace(lo - 0.15 * span, hi + 0.15 * span, 200)
    pdfs = {k: _kde_1d(v, grid) for k, v in samples.items()}

    def _overlap(k1: str, k2: str) -> float:
        if k1 not in pdfs or k2 not in pdfs:
            return np.nan
        p1, p2 = pdfs[k1], pdfs[k2]
        area = float(np.trapezoid(np.minimum(p1, p2), grid)) if hasattr(np, 'trapezoid') else float(np.trapz(np.minimum(p1, p2), grid))
        return float(np.clip(area * 100.0, 0.0, 100.0))

    return {
        'attr': attr,
        'grid': grid,
        'pdfs': pdfs,
        'overlap_brine_gas': _overlap('brine', 'gas'),
        'overlap_brine_oil': _overlap('brine', 'oil'),
        'separation_brine_gas': 100.0 - _overlap('brine', 'gas') if np.isfinite(_overlap('brine', 'gas')) else np.nan,
        'separation_brine_oil': 100.0 - _overlap('brine', 'oil') if np.isfinite(_overlap('brine', 'oil')) else np.nan,
    }


def classify_avo(r0: float, gradient: float) -> str:
    """Classify AVO anomaly into standard Rutherford-Williams / Castagna classes I, II, IIp, III, IV."""
    if not (np.isfinite(r0) and np.isfinite(gradient)):
        return '无效'
    if r0 > 0.025 and gradient < 0:
        return 'Class I（高阻抗，振幅随偏移距减弱）'
    if -0.025 <= r0 <= 0.025 and gradient < 0:
        return 'Class IIp（近零正截距，中远道极性反转）' if r0 > 0 else 'Class II（近零负截距，振幅随偏移距增强）'
    if r0 < -0.025 and gradient < 0:
        return 'Class III（低阻抗亮点，负振幅随偏移距增强）'
    if r0 < -0.025 and gradient >= 0:
        return 'Class IV（低阻抗，负振幅随偏移距减弱）'
    return '正梯度异常（非典型硬界面）'


def zoeppritz_rpp_safe(vp1: float, vs1: float, rho1_g_cc: float, vp2: float, vs2: float, rho2_g_cc: float, theta_deg: np.ndarray) -> tuple[np.ndarray, float]:
    """Evaluate exact Zoeppritz Rpp(theta) safely up to the critical angle."""
    theta = np.asarray(theta_deg, dtype=float)
    theta_crit = float(np.degrees(np.arcsin(vp1 / vp2))) if vp2 > vp1 and vp1 > 0 else 90.0
    sub = theta < (theta_crit - 0.15)
    rpp = np.full(len(theta), np.nan, dtype=float)
    if sub.any():
        with np.errstate(all='ignore'):
            r_val, _ = AVO.zoeppritz(vp1, vs1, rho1_g_cc * 1000.0, vp2, vs2, rho2_g_cc * 1000.0, theta[sub])
        rpp[sub] = np.real(r_val)
    return rpp, theta_crit


def compute_avo_analysis(
    fluid_result: dict[str, Any],
    *,
    interface: str = 'top',
    cap_thickness_m: float = 30.0,
    max_angle: float = 45.0,
    layer1_override: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Compute exact Zoeppritz AVO curves, R0-G crossplot data, AVO class, and polarity reversal angle."""
    depth = fluid_result['depth']
    z_top = fluid_result['z_top']
    z_base = fluid_result['z_base']
    scenarios = fluid_result['scenarios']
    insitu = scenarios['insitu']

    def _median_props(sc: dict[str, np.ndarray], mask: np.ndarray) -> tuple[float, float, float]:
        m = mask & np.isfinite(sc['VP']) & np.isfinite(sc['VS']) & np.isfinite(sc['DEN'])
        if not m.any():
            m = np.isfinite(sc['VP']) & np.isfinite(sc['VS']) & np.isfinite(sc['DEN'])
        if not m.any():
            return np.nan, np.nan, np.nan
        return (
            float(np.nanmedian(sc['VP'][m])),
            float(np.nanmedian(sc['VS'][m])),
            float(np.nanmedian(sc['DEN'][m])),
        )

    res_mask = (depth >= z_top) & (depth <= z_base)
    if not res_mask.any():
        res_mask = np.ones(len(depth), dtype=bool)

    if interface == 'base':
        shale_mask = (depth > z_base) & (depth <= z_base + max(cap_thickness_m, 2.0))
        if not (shale_mask & np.isfinite(insitu['VP'])).any():
            shale_mask = depth > z_base
    else:
        shale_mask = (depth >= z_top - max(cap_thickness_m, 2.0)) & (depth < z_top)
        if not (shale_mask & np.isfinite(insitu['VP'])).any():
            shale_mask = depth < z_top

    if layer1_override is not None:
        shale_props = tuple(float(x) for x in layer1_override)
    elif (shale_mask & np.isfinite(insitu['VP'])).any():
        shale_props = _median_props(insitu, shale_mask)
    else:
        # Fallback: take top 20% of modeled interval as sealing background
        idx_cut = max(1, len(depth) // 5)
        fallback = np.zeros(len(depth), dtype=bool)
        if interface == 'base':
            fallback[-idx_cut:] = True
        else:
            fallback[:idx_cut] = True
        shale_props = _median_props(insitu, fallback)

    angles = np.linspace(0.0, float(np.clip(max_angle, 15.0, 55.0)), 91)
    curves: dict[str, dict[str, Any]] = {}
    for key in ('insitu', 'brine', 'oil', 'gas'):
        res_props = _median_props(scenarios[key], res_mask)
        if interface == 'base':
            vp1, vs1, rho1 = res_props
            vp2, vs2, rho2 = shale_props
        else:
            vp1, vs1, rho1 = shale_props
            vp2, vs2, rho2 = res_props
        if not all(np.isfinite(x) and x > 0 for x in (vp1, vs1, rho1, vp2, vs2, rho2)):
            continue
        rpp, theta_crit = zoeppritz_rpp_safe(vp1, vs1, rho1, vp2, vs2, rho2, angles)
        _, _, r0, grad = AVO.Aki_Richards(angles, vp1, vp2, vs1, vs2, rho1 * 1000.0, rho2 * 1000.0)
        r0_f = float(np.asarray(r0).ravel()[0])
        grad_f = float(np.asarray(grad).ravel()[0])
        # Polarity reversal angle (sign change in finite Rpp)
        rev_angle = np.nan
        fin = np.isfinite(rpp)
        if fin.sum() >= 2:
            rf = rpp[fin]
            af = angles[fin]
            crossings = np.where(np.signbit(rf[:-1]) != np.signbit(rf[1:]))[0]
            if len(crossings):
                idx = int(crossings[0])
                denom = rf[idx + 1] - rf[idx]
                rev_angle = float(af[idx] - rf[idx] * (af[idx + 1] - af[idx]) / denom) if abs(denom) > 1e-12 else float(af[idx])
        curves[key] = {
            'vp1': vp1, 'vs1': vs1, 'rho1': rho1,
            'vp2': vp2, 'vs2': vs2, 'rho2': rho2,
            'rpp': rpp,
            'r0': r0_f,
            'gradient': grad_f,
            'theta_crit': theta_crit,
            'reversal_angle': rev_angle,
            'avo_class': classify_avo(r0_f, grad_f),
        }

    # Background mudrock trend slope in R0-G space: Castagna G_bg ≈ (1 - 8 * (Vs/Vp)^2) * R0
    bg_ratio = shale_props[1] / shale_props[0] if (np.isfinite(shale_props[0]) and shale_props[0] > 0) else 0.5
    bg_slope = 1.0 - 8.0 * (bg_ratio ** 2)

    return {
        'interface': interface,
        'angles': angles,
        'shale_props': shale_props,
        'curves': curves,
        'bg_slope': float(bg_slope),
    }


def backus_upscale(depth: np.ndarray, vp: np.ndarray, vs: np.ndarray, rho: np.ndarray, window_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform isotropic vertical Backus equivalent-medium upscaling over a sliding depth window."""
    z = np.asarray(depth, dtype=float)
    vp = np.asarray(vp, dtype=float)
    vs = np.asarray(vs, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if window_m <= 0 or len(z) < 3:
        return vp.copy(), vs.copy(), rho.copy()

    dz_arr = np.diff(z)
    dz_pos = dz_arr[dz_arr > 0]
    if not len(dz_pos):
        return vp.copy(), vs.copy(), rho.copy()
    dz = float(np.median(dz_pos))
    half_win = max(1, int(round(0.5 * float(window_m) / dz)))
    if half_win < 1:
        return vp.copy(), vs.copy(), rho.copy()

    valid = np.isfinite(vp) & np.isfinite(vs) & np.isfinite(rho) & (vp > 0) & (vs > 0) & (rho > 0)
    with np.errstate(all='ignore'):
        m_mod = rho * (vp ** 2) * 1e-6  # GPa
        mu = rho * (vs ** 2) * 1e-6     # GPa
        inv_m = np.where(valid, 1.0 / m_mod, np.nan)
        inv_mu = np.where(valid, 1.0 / mu, np.nan)
        rho_v = np.where(valid, rho, np.nan)

    def _boxcar_nanmean(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr)
        return s.rolling(window=2 * half_win + 1, min_periods=1, center=True).mean().to_numpy(dtype=float)

    avg_inv_m = _boxcar_nanmean(inv_m)
    avg_inv_mu = _boxcar_nanmean(inv_mu)
    avg_rho = _boxcar_nanmean(rho_v)
    with np.errstate(all='ignore'):
        c33 = 1.0 / avg_inv_m
        c44 = 1.0 / avg_inv_mu
        vp_eff = np.sqrt(c33 / avg_rho) * 1e3
        vs_eff = np.sqrt(c44 / avg_rho) * 1e3
    vp_eff = np.where(valid & np.isfinite(vp_eff), vp_eff, vp)
    vs_eff = np.where(valid & np.isfinite(vs_eff), vs_eff, vs)
    avg_rho = np.where(valid & np.isfinite(avg_rho), avg_rho, rho)
    return vp_eff, vs_eff, avg_rho


def ricker_wavelet(f0_hz: float, dt_s: float, phase_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a peak-normalized Ricker wavelet with optional constant phase rotation."""
    f0 = float(np.clip(f0_hz, 5.0, 150.0))
    half_len = max(int(round(1.5 / (f0 * dt_s))), 16)
    t = np.arange(-half_len, half_len + 1, dtype=float) * dt_s
    pf2 = (math.pi * f0 * t) ** 2
    w = (1.0 - 2.0 * pf2) * np.exp(-pf2)
    if abs(phase_deg) > 1e-6:
        # Constant phase rotation via FFT Hilbert transform
        n = len(w)
        spec = np.fft.fft(w)
        h = np.zeros(n)
        if n % 2 == 0:
            h[0] = h[n // 2] = 1.0
            h[1:n // 2] = 2.0
        else:
            h[0] = 1.0
            h[1:(n + 1) // 2] = 2.0
        analytic = np.fft.ifft(spec * h)
        rad = math.radians(float(phase_deg))
        w = np.real(analytic) * math.cos(rad) - np.imag(analytic) * math.sin(rad)
    peak = float(np.max(np.abs(w))) if len(w) else 1.0
    if peak > 0:
        w = w / peak
    return t, w


def compute_synthetic_gather(
    fluid_result: dict[str, Any],
    *,
    f0_hz: float = 30.0,
    phase_deg: float = 0.0,
    backus_window_m: float = 10.0,
    max_angle: float = 40.0,
    n_angles: int = 21,
    dt_ms: float = 1.0,
    pad_m: float = 60.0,
    align_time: bool = False,
) -> dict[str, Any]:
    """Compute Backus-upscaled synthetic AVO angle gathers & Near/Mid/Far angle stacks for all 4 scenarios."""
    depth = fluid_result['depth']
    z_top = fluid_result['z_top']
    z_base = fluid_result['z_base']
    scenarios = fluid_result['scenarios']

    # Crop to padded window around target zone for crisp visualization and fast convolution
    z_lo = max(float(np.nanmin(depth)), z_top - max(pad_m, 10.0))
    z_hi = min(float(np.nanmax(depth)), z_base + max(pad_m, 10.0))
    win = (depth >= z_lo) & (depth <= z_hi)
    if win.sum() < 5:
        win = np.ones(len(depth), dtype=bool)
    z_w = depth[win]

    # Build shared reference time axis from In-situ Vp (ms)
    def _clean_fill(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr).interpolate(limit_direction='both')
        return s.to_numpy(dtype=float)

    vp_ref = _clean_fill(scenarios['insitu']['VP'][win])
    if not np.isfinite(vp_ref).all() or (vp_ref <= 0).any():
        raise ValueError('当前区间内缺少有效纵波速度，无法生成合成角道集')

    def _twt_ms(z_arr: np.ndarray, vp_arr: np.ndarray) -> np.ndarray:
        dz = np.diff(z_arr)
        v_mid = 0.5 * (vp_arr[:-1] + vp_arr[1:])
        dt_steps = 2.0 * dz / np.maximum(v_mid, 100.0) * 1000.0  # ms
        return np.concatenate([[0.0], np.cumsum(dt_steps)])

    twt_ref = _twt_ms(z_w, vp_ref)
    t_end = float(twt_ref[-1])
    if t_end <= dt_ms * 4:
        raise ValueError('所选区间双程旅行时过短，请适当增大井段范围')
    t_grid = np.arange(0.0, t_end + 0.5 * dt_ms, dt_ms)
    t_top_ms = float(np.interp(z_top, z_w, twt_ref))
    t_base_ms = float(np.interp(z_base, z_w, twt_ref))

    angles = np.linspace(0.0, float(np.clip(max_angle, 15.0, 48.0)), max(5, int(n_angles)))
    _, wav = ricker_wavelet(f0_hz, dt_ms / 1000.0, phase_deg=phase_deg)

    gathers: dict[str, np.ndarray] = {}
    stacks: dict[str, dict[str, np.ndarray]] = {}
    twt_markers: dict[str, tuple[float, float]] = {}

    near_m = angles <= 15.0
    mid_m = (angles > 15.0) & (angles <= 28.0)
    far_m = angles > 28.0
    if not mid_m.any():
        mid_m = (angles >= angles[len(angles) // 3]) & (angles <= angles[2 * len(angles) // 3])
    if not far_m.any():
        far_m = angles >= angles[2 * len(angles) // 3]

    global_max = 1e-6
    for key in ('insitu', 'brine', 'oil', 'gas'):
        sc = scenarios[key]
        vp_s = _clean_fill(sc['VP'][win])
        vs_s = _clean_fill(sc['VS'][win])
        rho_s = _clean_fill(sc['DEN'][win])
        if backus_window_m > 0:
            vp_s, vs_s, rho_s = backus_upscale(z_w, vp_s, vs_s, rho_s, backus_window_m)
        twt_s = twt_ref if align_time else _twt_ms(z_w, vp_s)
        twt_markers[key] = (float(np.interp(z_top, z_w, twt_s)), float(np.interp(z_base, z_w, twt_s)))

        vp_t = np.interp(t_grid, twt_s, vp_s)
        vs_t = np.interp(t_grid, twt_s, vs_s)
        rho_t = np.interp(t_grid, twt_s, rho_s)

        nt = len(t_grid)
        na = len(angles)
        refl = np.zeros((nt, na), dtype=float)
        # Vectorized Aki-Richards across all time interfaces + exact Zoeppritz where sub-critical
        vp1, vp2 = vp_t[:-1], vp_t[1:]
        vs1, vs2 = vs_t[:-1], vs_t[1:]
        r1, r2 = rho_t[:-1] * 1000.0, rho_t[1:] * 1000.0
        with np.errstate(all='ignore'):
            rpp_ar, _, _, _ = AVO.Aki_Richards(angles, vp1, vp2, vs1, vs2, r1, r2)
        rpp_ar = np.where(np.isfinite(rpp_ar), np.clip(rpp_ar, -1.0, 1.0), 0.0)
        refl[1:, :] = rpp_ar

        gather = np.zeros_like(refl)
        for j in range(na):
            gather[:, j] = np.convolve(refl[:, j], wav, mode='same')
        gathers[key] = gather
        global_max = max(global_max, float(np.nanmax(np.abs(gather))))
        stacks[key] = {
            'near': np.mean(gather[:, near_m], axis=1),
            'mid': np.mean(gather[:, mid_m], axis=1),
            'far': np.mean(gather[:, far_m], axis=1),
        }

    return {
        't_ms': t_grid,
        'angles': angles,
        'z_window': (z_lo, z_hi),
        't_top_ms': t_top_ms,
        't_base_ms': t_base_ms,
        'twt_markers': twt_markers,
        'gathers': gathers,
        'stacks': stacks,
        'global_max': global_max,
        'wavelet': wav,
        'f0_hz': float(f0_hz),
        'phase_deg': float(phase_deg),
        'backus_window_m': float(backus_window_m),
    }


def export_fluid_scenarios_csv(fluid_result: dict[str, Any], path) -> None:
    """Export all 4 fluid substitution scenario curves to a single clean CSV table."""
    cols: dict[str, np.ndarray] = {
        'Depth': fluid_result['depth'],
        'phi': fluid_result['phi'],
        'sw_insitu': fluid_result['sw'],
    }
    for key in ('insitu', 'brine', 'oil', 'gas'):
        sc = fluid_result['scenarios'][key]
        for attr in ('VP', 'VS', 'DEN', 'IP', 'VPVS', 'POISSON', 'LAMBDA_RHO', 'MU_RHO'):
            cols[f'{attr}_{key}'] = sc[attr]
    pd.DataFrame(cols).to_csv(path, index=False, encoding='utf-8-sig')
