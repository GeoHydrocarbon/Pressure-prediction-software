"""1D Coupled Basin Modeling Solver (Burial, Irreversible Compaction, Transient Thermal, Easy%Ro, Kinetics, Overpressure)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
import numpy as np
from scipy.linalg import solve_banded

from .lithology import (
    CP_WATER,
    FluidRockConstants,
    G,
    RHO_WATER_REF,
    WATER_COMPRESSIBILITY,
    LithologyProps,
    bulk_thermal_conductivity,
    compute_permeability,
    water_viscosity,
)
from .guo_overpressure import GuoOverpressureParams, GuoOverpressureTracker, PaleoPressurePoint
from .kinetics import (
    BURNHAM_1989_TYPE_II,
    KINETIC_PRESETS,
    OIL_CRACK_E_KCAL,
    EasyRoModel,
    KerogenKinetics,
    KineticPreset,
    SEC_PER_MA,
)


@dataclass
class SourceRockSpec:
    """Organic geochemistry parameters for a source rock formation."""

    toc_wt_pct: float                       # Initial TOC (wt%)
    kinetic_name: str = "Type II (Burnham '89)"
    hi_mg_g: float | None = None            # Initial HI (mg HC / g TOC); None -> preset default
    expulsion_sat_threshold: float = 0.20   # Pore saturation threshold for expulsion

    def resolve_preset(self, presets: Mapping[str, KineticPreset] | None = None) -> KineticPreset:
        catalog = presets if presets is not None else KINETIC_PRESETS
        if self.kinetic_name not in catalog:
            raise ValueError(f"Unknown kinetic preset: {self.kinetic_name}")
        return catalog[self.kinetic_name]

    def resolve_hi(self, presets: Mapping[str, KineticPreset] | None = None) -> float:
        return float(self.hi_mg_g) if self.hi_mg_g is not None else self.resolve_preset(presets).default_hi


@dataclass
class LayerEvent:
    """Stratigraphic deposition ('F') or erosion ('E') event in BasinMod order (youngest first)."""

    name: str
    event_type: str                         # 'F' (Formation) or 'E' (Erosion)
    begin_age_ma: float                     # Age when event starts (Ma)
    top_depth_m: float | None = None        # Present top TVD (m) for 'F'
    present_thick_m: float | None = None    # Present thickness (m) for 'F'
    eroded_thick_m: float | None = None     # Eroded thickness (m, negative or positive) for 'E'
    lithology: LithologyProps | None = None
    source_rock: SourceRockSpec | None = None


@dataclass
class BasinModelConfig:
    """Configuration for a 1D basin modeling run."""

    events: list[LayerEvent]
    heat_flow_ages_ma: np.ndarray           # Ages (Ma), ascending or descending
    heat_flow_mw_m2: np.ndarray             # Basal heat flow (mW/m^2)
    surface_temp_c: float = 15.0            # Constant SWIT (C)
    surface_temp_ages_ma: np.ndarray | None = None
    surface_temp_values_c: np.ndarray | None = None
    max_dt_ma: float = 0.20                 # Max forward time step (Ma)
    target_sublayer_m: float = 35.0         # Target sublayer thickness (m)
    min_sublayers_per_fm: int = 4           # Minimum sublayers per formation
    apply_sekiguchi_temp_corr: bool = True  # BasinMod-aligned Sekiguchi (1984) matrix k(T)
    include_radiogenic_heat: bool = False   # BasinMod basal heat-flow mode defaults to no extra sediment radiogenic heat
    couple_compaction_overpressure: bool = True  # Whether overpressure slows compaction
    include_hc_overpressure: bool = True    # Include kerogen generation fluid expansion in pressure PDE
    fracture_grad_ratio: float = 0.85       # Hydraulic fracture cap as fraction of overburden stress
    salinity_frac: float = 0.035            # Pore brine salinity mass fraction
    calibrate_present_thickness: bool = True  # Calibrate solid thickness so 0 Ma matches present thickness
    apply_water_k_temp_corr: bool | None = None  # Deming & Chapman water k(T); None follows apply_sekiguchi_temp_corr
    thickness_calib_tol_m: float = 0.15
    thickness_calib_max_iter: int = 5
    thermal_picard_iters: int = 3
    fluid_constants: FluidRockConstants = field(default_factory=FluidRockConstants)
    kinetic_presets: dict[str, KineticPreset] | None = None
    thermal_model: str = "transient"        # 'transient' | 'steady_state' | 'gradient' | 'rifting'
    gradient_c_per_100m: float = 3.0        # Present-day / constant geothermal gradient (°C/100m) for 'gradient'
    gradient_ages_ma: np.ndarray | None = None
    gradient_values_c_per_100m: np.ndarray | None = None
    rifting_episodes: list[dict[str, float]] | None = None  # McKenzie rifting episodes for 'rifting'
    enable_oil_cracking: bool = True        # Secondary cracking of retained oil -> gas + coke at high T
    guo_overpressure: GuoOverpressureParams = field(default_factory=GuoOverpressureParams)
    paleo_pressure_points: list[PaleoPressurePoint] = field(default_factory=list)


def _rifting_dimensionless_factor(
    ages_ma: np.ndarray,
    episodes: list[dict[str, float]],
) -> np.ndarray:
    """Compute dimensionless McKenzie (1978) rifting heat-flow factor F(t) = q(t) / q0."""
    ages = np.asarray(ages_ma, dtype=float)
    factor = np.ones_like(ages, dtype=float)
    kappa_m2_s = 8.0e-7  # standard lithospheric thermal diffusivity

    for ep in episodes:
        t_start = float(ep.get("rift_start_ma", 50.0))
        t_end = float(ep.get("rift_end_ma", min(t_start, 35.0)))
        if t_end > t_start:
            t_start, t_end = t_end, t_start
        beta = max(float(ep.get("beta", 1.5)), 1.0)
        a_km = max(float(ep.get("litho_thickness_km", 125.0)), 30.0)
        tau_ma = ((a_km * 1000.0) ** 2 / (np.pi ** 2 * kappa_m2_s)) / SEC_PER_MA

        df_peak = beta - 1.0
        df = np.zeros_like(ages, dtype=float)

        dur = t_start - t_end
        if dur > 1e-6:
            syn_mask = (ages <= t_start) & (ages >= t_end)
            frac = np.clip((t_start - ages[syn_mask]) / dur, 0.0, 1.0)
            df[syn_mask] = df_peak * frac

        post_mask = ages < t_end
        if np.any(post_mask) and beta > 1.0 + 1e-6:
            dt_post = np.maximum(t_end - ages[post_mask], 0.0)
            series = np.zeros_like(dt_post, dtype=float)
            for n in range(1, 40):
                series += (beta / (n * np.pi)) * np.sin(n * np.pi / beta) * np.exp(-(n * n) * dt_post / max(tau_ma, 1.0))
            df[post_mask] = np.clip(2.0 * series, 0.0, df_peak)

        factor += df

    return np.maximum(factor, 1e-6)


def compute_rifting_heat_flow_details(
    ages_ma: np.ndarray,
    rifting_episodes: list[dict[str, float]] | None,
    default_base_hf_mw_m2: float = 45.0,
    *,
    present_hf_mw_m2: float | None = None,
    anchor_to_present: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """Compute BasinMod-aligned McKenzie rifting heat flow history anchored to present-day 0 Ma heat flow.

    Returns ``(q_history_mw_m2, q0_pre_rift_mw_m2, q_present_mw_m2, q_peak_mw_m2)``.
    When ``anchor_to_present=True`` (BasinMod 1-D default), the user-specified present-day heat flow
    ``q(0 Ma)`` is locked and the pre-rift equilibrium heat flow is back-calculated as
    ``q0 = q(0 Ma) / F(0 Ma)``.
    """
    ages = np.asarray(ages_ma, dtype=float)
    episodes = [ep for ep in (rifting_episodes or []) if isinstance(ep, dict)]
    if not episodes:
        q_val = max(float(present_hf_mw_m2 if present_hf_mw_m2 is not None else default_base_hf_mw_m2), 5.0)
        arr = np.full_like(ages, q_val, dtype=float)
        return arr, q_val, q_val, q_val

    factor = _rifting_dimensionless_factor(ages, episodes)
    f_now = float(_rifting_dimensionless_factor(np.array([0.0], dtype=float), episodes)[0])

    if present_hf_mw_m2 is not None:
        q_target_now = max(float(present_hf_mw_m2), 5.0)
        q0 = q_target_now / f_now
    elif anchor_to_present:
        ep0 = episodes[0]
        raw_now = ep0.get("present_hf_mw_m2", ep0.get("base_hf_mw_m2", default_base_hf_mw_m2))
        q_target_now = max(float(raw_now), 5.0)
        q0 = q_target_now / f_now
    else:
        ep0 = episodes[0]
        q0 = max(float(ep0.get("base_hf_mw_m2", default_base_hf_mw_m2)), 5.0)
        q_target_now = q0 * f_now

    q_hist = np.maximum(q0 * factor, 5.0)
    # Include rift-end ages when evaluating peak so peak readout is exact regardless of age sampling
    key_ages = np.unique(np.concatenate([ages.ravel(), np.array([0.0]), np.array([float(ep.get("rift_end_ma", 0.0)) for ep in episodes])]))
    q_peak = float(np.max(np.maximum(q0 * _rifting_dimensionless_factor(key_ages, episodes), 5.0)))
    return q_hist, float(q0), float(q_target_now), q_peak


def compute_rifting_heat_flow_history(
    ages_ma: np.ndarray,
    rifting_episodes: list[dict[str, float]] | None,
    default_base_hf_mw_m2: float = 45.0,
    *,
    present_hf_mw_m2: float | None = None,
    anchor_to_present: bool = True,
) -> np.ndarray:
    """McKenzie (1978) 1D lithospheric stretching basal heat flow model (mW/m^2).

    Matches BasinMod 1-D Rifting Heat Flow: by default (``anchor_to_present=True``), anchors 0 Ma
    heat flow to ``present_hf_mw_m2`` (or ``episodes[0]['present_hf_mw_m2']`` / ``base_hf_mw_m2``)
    and automatically back-calculates the pre-rift equilibrium heat flow ``q0 = q(0) / F(0)``.
    """
    q_hist, _, _, _ = compute_rifting_heat_flow_details(
        ages_ma,
        rifting_episodes,
        default_base_hf_mw_m2=default_base_hf_mw_m2,
        present_hf_mw_m2=present_hf_mw_m2,
        anchor_to_present=anchor_to_present,
    )
    return q_hist


@dataclass
class HorizonTrace:
    """Time-series evolution for a formation top/mid/base horizon."""

    name: str
    ages_ma: np.ndarray
    depth_top_m: np.ndarray
    depth_mid_m: np.ndarray
    depth_base_m: np.ndarray
    temp_mid_c: np.ndarray
    ro_top: np.ndarray
    ro_mid: np.ndarray
    ro_base: np.ndarray
    tr_mid: np.ndarray
    gen_mg_g_toc: np.ndarray
    gen_rate_mg_g_toc_ma: np.ndarray
    expelled_mg_g_toc: np.ndarray
    overpressure_comp_mpa: np.ndarray
    overpressure_total_mpa: np.ndarray
    pore_pressure_mpa: np.ndarray
    hydrostatic_mpa: np.ndarray
    lithostatic_mpa: np.ndarray
    pressure_coeff: np.ndarray
    oil_gen_mg_g_toc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    gas_gen_mg_g_toc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    sec_gas_mg_g_toc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    oil_gen_rate_mg_g_toc_ma: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    gas_gen_rate_mg_g_toc_ma: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    oil_expelled_mg_g_toc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    gas_expelled_mg_g_toc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    overpressure_guo_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    pore_pressure_guo_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    pressure_coeff_guo: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    overpressure_guo_unconstrained_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    pore_pressure_guo_unconstrained_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    pressure_coeff_guo_unconstrained: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))


@dataclass
class BasinSimulationResult:
    """Complete 1D basin modeling output across geological time and present-day depth."""

    ages_ma: np.ndarray                             # Shape (T,) from oldest to 0 Ma
    formation_names: list[str]                      # Retained formations, shallowest -> deepest
    horizon_traces: dict[str, HorizonTrace]         # Per retained formation evolution
    # Snapshots on a uniform time list for 2D burial-time contour plotting
    snapshot_depths_m: list[np.ndarray]             # Cell center depths at each time step
    snapshot_temps_c: list[np.ndarray]
    snapshot_ro: list[np.ndarray]
    snapshot_phi: list[np.ndarray]
    snapshot_op_comp_mpa: list[np.ndarray]
    snapshot_op_total_mpa: list[np.ndarray]
    snapshot_pp_mpa: list[np.ndarray]
    snapshot_pc: list[np.ndarray]
    # Present-day (0 Ma) vertical profile
    present_depth_m: np.ndarray
    present_temp_c: np.ndarray
    present_ro: np.ndarray
    present_phi: np.ndarray
    present_k_bulk: np.ndarray
    present_op_comp_mpa: np.ndarray
    present_op_total_mpa: np.ndarray
    present_pp_mpa: np.ndarray
    present_hydro_mpa: np.ndarray
    present_litho_mpa: np.ndarray
    present_pc: np.ndarray
    present_formation_idx: np.ndarray
    present_thickness_check: list[dict[str, float | str]]
    # Guo Xiaowen analytical oil/gas generation overpressure outputs (backward-compatible defaults)
    snapshot_op_guo_mpa: list[np.ndarray] = field(default_factory=list)
    snapshot_pp_guo_mpa: list[np.ndarray] = field(default_factory=list)
    snapshot_pc_guo: list[np.ndarray] = field(default_factory=list)
    snapshot_op_guo_unconstrained_mpa: list[np.ndarray] = field(default_factory=list)
    snapshot_pp_guo_unconstrained_mpa: list[np.ndarray] = field(default_factory=list)
    snapshot_pc_guo_unconstrained: list[np.ndarray] = field(default_factory=list)
    present_op_guo_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    present_pp_guo_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    present_pc_guo: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    present_op_guo_unconstrained_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    present_pp_guo_unconstrained_mpa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    present_pc_guo_unconstrained: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    paleo_pressure_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    guo_meta: dict[str, Any] = field(default_factory=dict)


def _athy_solid_thickness(z_top: float, z_bot: float, phi0: float, k_per_km: float) -> float:
    """Analytical solid grain thickness integrating (1 - phi0 * exp(-k*z)) from z_top to z_bot."""
    dz = max(z_bot - z_top, 0.0)
    k = k_per_km / 1000.0
    if k <= 1e-12 or phi0 <= 0.0:
        return dz * (1.0 - phi0)
    return dz + (phi0 / k) * (np.exp(-k * z_bot) - np.exp(-k * z_top))


def _interp_history(ages_ma: np.ndarray, values: np.ndarray, age: float) -> float:
    order = np.argsort(ages_ma)
    return float(np.interp(age, ages_ma[order], values[order]))


def _prepend_1d(arr: np.ndarray, val: Any) -> np.ndarray:
    """Fast scalar prepend to 1D NumPy array without np.insert axis-normalization overhead."""
    out = np.empty(arr.size + 1, dtype=arr.dtype)
    out[0] = val
    out[1:] = arr
    return out


def _prepend_ones_row(arr: np.ndarray, ncols: int) -> np.ndarray:
    """Fast row-of-ones prepend to 2D NumPy array without np.vstack overhead."""
    out = np.empty((arr.shape[0] + 1, ncols), dtype=float)
    out[0, :] = 1.0
    out[1:, :] = arr
    return out


def _solve_tridiag(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve tridiagonal system using SciPy LAPACK banded solver."""
    n = len(diag)
    if n == 1:
        return np.array([rhs[0] / diag[0]], dtype=float)
    ab = np.zeros((3, n), dtype=float)
    ab[0, 1:] = upper
    ab[1, :] = diag
    ab[2, :-1] = lower
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False, check_finite=False)


def _solve_thermal_step(
    temp_prev: np.ndarray,
    dz: np.ndarray,
    phi: np.ndarray,
    rho_m: np.ndarray,
    cp_m: np.ndarray,
    k_m20: np.ndarray,
    rad_m: np.ndarray,
    t_surf: float,
    q_basal_w_m2: float,
    dt_sec: float,
    apply_temp_corr: bool,
    apply_water_temp_corr: bool | None = None,
    constants: FluidRockConstants | None = None,
    picard_iters: int = 3,
    steady_state: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Implicit 1D finite-volume transient or steady-state heat conduction solver with Picard k(T)."""
    c = constants or FluidRockConstants()
    n = len(dz)
    temp = temp_prev.copy()
    rho_cp_vol = (1.0 - phi) * rho_m * cp_m + phi * c.rho_water_ref * c.cp_water
    cap = np.zeros(n, dtype=float) if steady_state else (rho_cp_vol * dz)  # J / (m^2 * K)
    q_rad = rad_m * (1.0 - phi) * dz  # W / m^2

    k_bulk = bulk_thermal_conductivity(
        k_m20,
        phi,
        temp,
        apply_temp_correction=apply_temp_corr,
        apply_water_temp_correction=apply_water_temp_corr,
        constants=c,
    )
    n_iter = max(int(picard_iters), 1) if (apply_temp_corr or bool(apply_water_temp_corr)) else 1
    for _ in range(n_iter):
        k_bulk = bulk_thermal_conductivity(
            k_m20,
            phi,
            temp,
            apply_temp_correction=apply_temp_corr,
            apply_water_temp_correction=apply_water_temp_corr,
            constants=c,
        )
        # Interface conductances G_{i+1/2} between cell i and cell i+1
        if n > 1:
            g_face = 1.0 / (0.5 * dz[:-1] / k_bulk[:-1] + 0.5 * dz[1:] / k_bulk[1:])
        else:
            g_face = np.zeros(0, dtype=float)
        g_top = 2.0 * k_bulk[0] / max(dz[0], 1e-6)

        diag = cap / dt_sec
        rhs = (cap / dt_sec) * temp_prev + q_rad
        lower = np.zeros(max(n - 1, 0), dtype=float)
        upper = np.zeros(max(n - 1, 0), dtype=float)

        # Top Dirichlet boundary
        diag[0] += g_top
        rhs[0] += g_top * t_surf

        # Internal faces
        if n > 1:
            diag[:-1] += g_face
            diag[1:] += g_face
            upper[:] = -g_face
            lower[:] = -g_face

        # Basal Neumann heat flow boundary
        rhs[-1] += q_basal_w_m2

        temp = _solve_tridiag(lower, diag, upper, rhs)

    return temp, k_bulk


def _solve_pressure_step(
    dp_prev: np.ndarray,
    dz: np.ndarray,
    phi: np.ndarray,
    beta_stress: np.ndarray,
    perm: np.ndarray,
    visc: np.ndarray,
    d_sig_hydro_load: np.ndarray,
    is_loading: np.ndarray,
    hc_source_rate_s: np.ndarray,
    sigma_v: np.ndarray,
    p_hydro: np.ndarray,
    fracture_grad_ratio: float,
    dt_sec: float,
    constants: FluidRockConstants | None = None,
) -> np.ndarray:
    """Implicit 1D finite-volume excess pore pressure diffusion solver (pybasin disequilibrium + HC source + frac cap)."""
    c = constants or FluidRockConstants()
    n = len(dz)
    comp_coeff = (phi / np.maximum(1.0 - phi, 0.05)) * beta_stress
    s_comp = np.where(is_loading, comp_coeff, c.unload_compaction_ratio * comp_coeff)
    s_total = np.maximum(phi * c.water_compressibility + s_comp, 1e-14)

    dp_max = np.maximum(fracture_grad_ratio * sigma_v - p_hydro, 0.0)
    perm_eff = perm.copy()

    dp = dp_prev.copy()
    for _ in range(3):
        if n > 1:
            t_face = 1.0 / (0.5 * dz[:-1] * visc[:-1] / perm_eff[:-1] + 0.5 * dz[1:] * visc[1:] / perm_eff[1:])
        else:
            t_face = np.zeros(0, dtype=float)
        t_top = 2.0 * perm_eff[0] / max(dz[0] * visc[0], 1e-30)

        storage_vol = s_total * dz
        diag = storage_vol / dt_sec
        load_source = s_comp * dz * (np.maximum(d_sig_hydro_load, 0.0) / dt_sec)
        unload_sink = (c.unload_compaction_ratio * comp_coeff) * dz * (np.minimum(d_sig_hydro_load, 0.0) / dt_sec)
        hc_source = hc_source_rate_s * dz

        rhs = (storage_vol / dt_sec) * dp_prev + load_source + unload_sink + hc_source
        lower = np.zeros(max(n - 1, 0), dtype=float)
        upper = np.zeros(max(n - 1, 0), dtype=float)

        diag[0] += t_top

        if n > 1:
            diag[:-1] += t_face
            diag[1:] += t_face
            upper[:] = -t_face
            lower[:] = -t_face

        dp = _solve_tridiag(lower, diag, upper, rhs)
        dp = np.maximum(dp, 0.0)

        exceeded = dp > dp_max * 1.001
        if not np.any(exceeded):
            break
        perm_eff = np.where(exceeded, np.minimum(perm_eff * c.fracture_perm_multiplier, 1e-13), perm_eff)

    return np.clip(dp, 0.0, dp_max)


def _prepare_chronological_plan(config: BasinModelConfig) -> tuple[list[dict], list[LayerEvent]]:
    """Build chronological (oldest -> youngest) deposition/erosion plan with solid thicknesses."""
    events = config.events
    if not events:
        raise ValueError("No stratigraphic events provided.")

    # Compute end_age for each event (youngest -> oldest ordering in input)
    event_windows = []
    for idx, ev in enumerate(events):
        end_age = 0.0 if idx == 0 else events[idx - 1].begin_age_ma
        if ev.begin_age_ma <= end_age:
            raise ValueError(f"Event '{ev.name}' has begin_age ({ev.begin_age_ma}) <= end_age ({end_age}).")
        event_windows.append((ev, ev.begin_age_ma, end_age))

    # Reverse to chronological order (oldest -> youngest)
    chrono = list(reversed(event_windows))
    retained_formations = [ev for ev in events if ev.event_type.upper() == "F"]
    if not retained_formations:
        raise ValueError("At least one deposition ('F') formation is required.")

    plan: list[dict] = []
    fm_index_map = {ev.name: i for i, ev in enumerate(retained_formations)}

    # Pre-scan to attach eroded solid material to the immediately underlying formation
    # In BasinMod, an erosion event 'E' removes material deposited prior to erosion (top of underlying 'F').
    last_f_plan_idx: int | None = None
    for ev, t_start, t_end in chrono:
        ev_type = ev.event_type.upper()
        if ev_type == "F":
            if ev.lithology is None:
                raise ValueError(f"Formation '{ev.name}' missing lithology.")
            z_top = float(ev.top_depth_m or 0.0)
            thick = float(ev.present_thick_m or 0.0)
            h_solid = _athy_solid_thickness(z_top, z_top + thick, ev.lithology.phi0, ev.lithology.compaction_k)
            entry = {
                "name": ev.name,
                "type": "F",
                "t_start": t_start,
                "t_end": t_end,
                "lith": ev.lithology,
                "source_rock": ev.source_rock,
                "h_solid_retained": h_solid,
                "h_solid_eroded_extra": 0.0,
                "present_thick_m": thick,
                "fm_id": fm_index_map[ev.name],
            }
            plan.append(entry)
            last_f_plan_idx = len(plan) - 1
        elif ev_type == "E":
            erod_thick = abs(float(ev.eroded_thick_m or 0.0))
            if last_f_plan_idx is None:
                raise ValueError(f"Erosion event '{ev.name}' has no underlying formation.")
            base_entry = plan[last_f_plan_idx]
            lith = ev.lithology or base_entry["lith"]
            # Estimate solid thickness of eroded section (compacted from 0..erod_thick before erosion)
            h_solid_erod = _athy_solid_thickness(0.0, erod_thick, lith.phi0, lith.compaction_k)
            base_entry["h_solid_eroded_extra"] += h_solid_erod
            plan.append({
                "name": ev.name,
                "type": "E",
                "t_start": t_start,
                "t_end": t_end,
                "lith": lith,
                "h_solid_to_remove": h_solid_erod,
                "target_fm_name": base_entry["name"],
            })
        else:
            raise ValueError(f"Unknown event type '{ev.event_type}' for '{ev.name}'.")

    return plan, retained_formations


def _run_forward_pass(
    config: BasinModelConfig,
    plan: list[dict],
    retained_formations: list[LayerEvent],
    solid_scale_by_fm: Mapping[int, float] | None = None,
) -> BasinSimulationResult:
    """Execute one complete forward 1D coupled basin simulation from oldest event to 0 Ma."""
    ages_list: list[float] = []
    for item in plan:
        t0, t1 = item["t_start"], item["t_end"]
        n_steps = max(int(np.ceil((t0 - t1) / config.max_dt_ma)), 2)
        seg = np.linspace(t0, t1, n_steps + 1)
        if not ages_list:
            ages_list.extend(seg.tolist())
        else:
            ages_list.extend(seg[1:].tolist())
    ages = np.array(ages_list, dtype=float)

    # Select source rock kinetic preset (use first defined source rock preset or default Burnham '89 Type II)
    consts = config.fluid_constants
    preset_catalog = config.kinetic_presets if config.kinetic_presets is not None else KINETIC_PRESETS
    active_preset = preset_catalog.get("Type II (Burnham '89)", BURNHAM_1989_TYPE_II)
    expulsion_thresh = 0.20
    for fm in retained_formations:
        if fm.source_rock is not None:
            active_preset = fm.source_rock.resolve_preset(preset_catalog)
            expulsion_thresh = fm.source_rock.expulsion_sat_threshold
            break

    # Active cell state arrays (ordered shallowest -> deepest)
    h_solid = np.zeros(0, dtype=float)
    phi = np.zeros(0, dtype=float)
    phi0 = np.zeros(0, dtype=float)
    beta_stress = np.zeros(0, dtype=float)
    rho_m = np.zeros(0, dtype=float)
    cp_m = np.zeros(0, dtype=float)
    k_m20 = np.zeros(0, dtype=float)
    rad_m = np.zeros(0, dtype=float)
    log10_k_ref = np.zeros(0, dtype=float)
    phi_ref = np.zeros(0, dtype=float)
    perm_slope = np.zeros(0, dtype=float)
    k_min = np.zeros(0, dtype=float)
    k_max = np.zeros(0, dtype=float)
    toc_arr = np.zeros(0, dtype=float)
    hi_arr = np.zeros(0, dtype=float)
    fm_id_arr = np.zeros(0, dtype=int)

    sigma_eff_max = np.zeros(0, dtype=float)
    sig_hydro_max = np.zeros(0, dtype=float)
    prev_sig_hydro = np.zeros(0, dtype=float)
    temp = np.zeros(0, dtype=float)
    dp_comp = np.zeros(0, dtype=float)
    dp_total = np.zeros(0, dtype=float)
    fm_names_by_id = {idx: fm.name for idx, fm in enumerate(retained_formations)}
    # Resolve formation top/base depths at 0 Ma so depth-specified paleo points map to exact sublayers
    fm_depth_ranges_0ma: dict[str, tuple[float, float]] = {}
    z_cursor_0 = 0.0
    for fm in retained_formations:
        top_0 = float(fm.top_depth_m) if fm.top_depth_m is not None else z_cursor_0
        thick_0 = float(fm.present_thick_m or 0.0)
        fm_depth_ranges_0ma[fm.name] = (top_0, top_0 + thick_0)
        z_cursor_0 = top_0 + thick_0

    resolved_paleo_points: list[PaleoPressurePoint] = []
    event_rel_frac: dict[int, float] = {}
    for ev_idx, pt in enumerate(config.paleo_pressure_points or []):
        pt_copy = PaleoPressurePoint.from_dict(pt.to_dict())
        if pt_copy.depth_m is not None:
            matched_fm = ""
            for fm_n, (z0, z1) in fm_depth_ranges_0ma.items():
                if z0 - 1e-6 <= pt_copy.depth_m <= z1 + 1e-6:
                    matched_fm = fm_n
                    break
            if not pt_copy.formation and matched_fm:
                pt_copy.formation = matched_fm
            if pt_copy.formation in fm_depth_ranges_0ma:
                z0, z1 = fm_depth_ranges_0ma[pt_copy.formation]
                event_rel_frac[ev_idx] = float(np.clip((pt_copy.depth_m - z0) / max(z1 - z0, 1e-6), 0.0, 1.0))
        resolved_paleo_points.append(pt_copy)

    has_tectonic_constraints = any(
        pt.role == "tectonic_expulsion" for pt in resolved_paleo_points
    )
    guo_tracker = GuoOverpressureTracker(
        0,
        params=config.guo_overpressure,
        paleo_points=resolved_paleo_points,
        apply_tectonic_constraints=True,
    )
    guo_tracker_unconstrained = (
        GuoOverpressureTracker(
            0,
            params=config.guo_overpressure,
            paleo_points=[],
            apply_tectonic_constraints=False,
        )
        if has_tectonic_constraints
        else None
    )
    dp_guo_mpa = np.zeros(0, dtype=float)
    pp_guo_mpa = np.zeros(0, dtype=float)
    pc_guo = np.zeros(0, dtype=float)
    dp_guo_unc_mpa = np.zeros(0, dtype=float)
    pp_guo_unc_mpa = np.zeros(0, dtype=float)
    pc_guo_unc = np.zeros(0, dtype=float)

    # Kinetic state arrays (index aligned with cells: row 0 = shallowest)
    easy_ro_rem = np.zeros((0, 20), dtype=float)
    kerogen_rem = np.zeros((0, len(active_preset.e_kcal)), dtype=float)
    kerogen_prev_tr = np.zeros(0, dtype=float)
    kerogen_prev_oil_tr = np.zeros(0, dtype=float)
    kerogen_prev_gas_tr = np.zeros(0, dtype=float)
    oil_crack_rem = np.zeros((0, len(OIL_CRACK_E_KCAL)), dtype=float)
    oil_crack_prev_tr = np.zeros(0, dtype=float)
    cum_cracked_oil = np.zeros(0, dtype=float)
    cum_sec_gas = np.zeros(0, dtype=float)
    latest_tr = np.zeros(0, dtype=float)
    latest_gen = np.zeros(0, dtype=float)
    latest_gen_rate = np.zeros(0, dtype=float)
    latest_expel = np.zeros(0, dtype=float)
    latest_oil_gen = np.zeros(0, dtype=float)
    latest_gas_gen = np.zeros(0, dtype=float)
    latest_sec_gas = np.zeros(0, dtype=float)
    latest_oil_rate = np.zeros(0, dtype=float)
    latest_gas_rate = np.zeros(0, dtype=float)
    latest_oil_expel = np.zeros(0, dtype=float)
    latest_gas_expel = np.zeros(0, dtype=float)

    def get_swit(age: float) -> float:
        if config.surface_temp_ages_ma is not None and config.surface_temp_values_c is not None:
            return _interp_history(config.surface_temp_ages_ma, config.surface_temp_values_c, age)
        return float(config.surface_temp_c)

    def get_hf_w_m2(age: float) -> float:
        return _interp_history(config.heat_flow_ages_ma, config.heat_flow_mw_m2, age) * 1e-3

    # Storage for snapshots and per-formation traces
    n_times = len(ages)
    snap_depths: list[np.ndarray] = []
    snap_temps: list[np.ndarray] = []
    snap_ro: list[np.ndarray] = []
    snap_phi: list[np.ndarray] = []
    snap_op_comp: list[np.ndarray] = []
    snap_op_total: list[np.ndarray] = []
    snap_pp: list[np.ndarray] = []
    snap_pc: list[np.ndarray] = []
    snap_op_guo: list[np.ndarray] = []
    snap_pp_guo: list[np.ndarray] = []
    snap_pc_guo: list[np.ndarray] = []
    snap_op_guo_unc: list[np.ndarray] = []
    snap_pp_guo_unc: list[np.ndarray] = []
    snap_pc_guo_unc: list[np.ndarray] = []

    fm_traces_raw = {
        fm.name: {
            k: np.full(n_times, np.nan, dtype=float)
            for k in (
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
        }
        for fm in retained_formations
    }

    def find_active_event(t_mid: float) -> dict:
        for item in plan:
            if item["t_start"] >= t_mid >= item["t_end"]:
                return item
        return plan[-1]

    deposited_retained = {item["name"]: 0.0 for item in plan if item["type"] == "F"}
    deposited_extra = {item["name"]: 0.0 for item in plan if item["type"] == "F"}

    k_bulk_curr = np.zeros(0, dtype=float)
    sigma_v_curr = np.zeros(0, dtype=float)
    p_hydro_curr = np.zeros(0, dtype=float)
    dz = np.zeros(0, dtype=float)
    z_mid = np.zeros(0, dtype=float)
    ro_curr = np.zeros(0, dtype=float)

    for step_idx, age in enumerate(ages):
        if step_idx == 0:
            snap_depths.append(np.zeros(0))
            snap_temps.append(np.zeros(0))
            snap_ro.append(np.zeros(0))
            snap_phi.append(np.zeros(0))
            snap_op_comp.append(np.zeros(0))
            snap_op_total.append(np.zeros(0))
            snap_pp.append(np.zeros(0))
            snap_pc.append(np.zeros(0))
            snap_op_guo.append(np.zeros(0))
            snap_pp_guo.append(np.zeros(0))
            snap_pc_guo.append(np.zeros(0))
            snap_op_guo_unc.append(np.zeros(0))
            snap_pp_guo_unc.append(np.zeros(0))
            snap_pc_guo_unc.append(np.zeros(0))
            continue

        t_prev = ages[step_idx - 1]
        t_curr = age
        dt_ma = t_prev - t_curr
        dt_sec = dt_ma * SEC_PER_MA
        t_mid = 0.5 * (t_prev + t_curr)
        ev = find_active_event(t_mid)

        t_surf = get_swit(t_curr)
        q_basal = get_hf_w_m2(t_curr)

        # 1. Deposit or erode solid rock at top of column
        if ev["type"] == "F":
            fm_id = ev["fm_id"]
            scale = 1.0 if solid_scale_by_fm is None else solid_scale_by_fm.get(fm_id, 1.0)
            total_ret = ev["h_solid_retained"] * scale
            total_ext = ev["h_solid_eroded_extra"]
            total_dep = total_ret + total_ext
            dur = ev["t_start"] - ev["t_end"]
            frac_step = dt_ma / dur
            dh_step = total_dep * frac_step

            rem_ret = max(total_ret - deposited_retained[ev["name"]], 0.0)
            dh_ret = min(dh_step, rem_ret)
            dh_ext = max(dh_step - dh_ret, 0.0)
            deposited_retained[ev["name"]] += dh_ret
            deposited_extra[ev["name"]] += dh_ext

            lith: LithologyProps = ev["lith"]
            src: SourceRockSpec | None = ev["source_rock"]

            def prepend_cell(dh_s: float, cell_fm_id: int) -> None:
                nonlocal h_solid, phi, phi0, beta_stress, rho_m, cp_m, k_m20, rad_m
                nonlocal log10_k_ref, phi_ref, perm_slope, k_min, k_max, toc_arr, hi_arr, fm_id_arr
                nonlocal sigma_eff_max, sig_hydro_max, prev_sig_hydro, temp, dp_comp, dp_total
                nonlocal easy_ro_rem, kerogen_rem, kerogen_prev_tr
                nonlocal kerogen_prev_oil_tr, kerogen_prev_gas_tr, oil_crack_rem, oil_crack_prev_tr, cum_cracked_oil, cum_sec_gas
                nonlocal latest_tr, latest_gen, latest_gen_rate, latest_expel
                nonlocal latest_oil_gen, latest_gas_gen, latest_sec_gas, latest_oil_rate, latest_gas_rate, latest_oil_expel, latest_gas_expel

                if dh_s <= 1e-9:
                    return
                target_solid = config.target_sublayer_m * (1.0 - lith.phi0 * 0.6)
                max_cell_solid = min(
                    target_solid,
                    (total_ret / config.min_sublayers_per_fm) if cell_fm_id >= 0 else max(total_ext / 3.0, 5.0),
                )
                if len(h_solid) > 0 and fm_id_arr[0] == cell_fm_id and (h_solid[0] + dh_s) <= max_cell_solid * 1.15:
                    h_solid[0] += dh_s
                    return

                h_solid = _prepend_1d(h_solid, dh_s)
                phi = _prepend_1d(phi, lith.phi0)
                phi0 = _prepend_1d(phi0, lith.phi0)
                beta_stress = _prepend_1d(beta_stress, lith.beta_stress_for(consts.rho_water_ref, consts.gravity))
                rho_m = _prepend_1d(rho_m, lith.rho_matrix)
                cp_m = _prepend_1d(cp_m, lith.heat_capacity)
                k_m20 = _prepend_1d(k_m20, lith.k_matrix_20)
                rad_m = _prepend_1d(rad_m, lith.radiogenic_heat)
                log10_k_ref = _prepend_1d(log10_k_ref, lith.log10_k_ref)
                phi_ref = _prepend_1d(phi_ref, lith.phi_ref)
                perm_slope = _prepend_1d(perm_slope, lith.perm_slope)
                k_min = _prepend_1d(k_min, lith.k_min)
                k_max = _prepend_1d(k_max, lith.k_max)
                toc_val = src.toc_wt_pct if (src is not None and cell_fm_id >= 0) else 0.0
                hi_val = src.resolve_hi(preset_catalog) if (src is not None and cell_fm_id >= 0) else 0.0
                toc_arr = _prepend_1d(toc_arr, toc_val)
                hi_arr = _prepend_1d(hi_arr, hi_val)
                fm_id_arr = _prepend_1d(fm_id_arr, cell_fm_id)

                sigma_eff_max = _prepend_1d(sigma_eff_max, 0.0)
                sig_hydro_max = _prepend_1d(sig_hydro_max, 0.0)
                prev_sig_hydro = _prepend_1d(prev_sig_hydro, 0.0)
                temp = _prepend_1d(temp, t_surf)
                dp_comp = _prepend_1d(dp_comp, 0.0)
                dp_total = _prepend_1d(dp_total, 0.0)
                guo_tracker.prepend_deposited(1)
                if guo_tracker_unconstrained is not None:
                    guo_tracker_unconstrained.prepend_deposited(1)

                easy_ro_rem = _prepend_ones_row(easy_ro_rem, 20)
                kerogen_rem = _prepend_ones_row(kerogen_rem, len(active_preset.e_kcal))
                kerogen_prev_tr = _prepend_1d(kerogen_prev_tr, 0.0)
                kerogen_prev_oil_tr = _prepend_1d(kerogen_prev_oil_tr, 0.0)
                kerogen_prev_gas_tr = _prepend_1d(kerogen_prev_gas_tr, 0.0)
                oil_crack_rem = _prepend_ones_row(oil_crack_rem, len(OIL_CRACK_E_KCAL))
                oil_crack_prev_tr = _prepend_1d(oil_crack_prev_tr, 0.0)
                cum_cracked_oil = _prepend_1d(cum_cracked_oil, 0.0)
                cum_sec_gas = _prepend_1d(cum_sec_gas, 0.0)
                latest_tr = _prepend_1d(latest_tr, 0.0)
                latest_gen = _prepend_1d(latest_gen, 0.0)
                latest_gen_rate = _prepend_1d(latest_gen_rate, 0.0)
                latest_expel = _prepend_1d(latest_expel, 0.0)
                latest_oil_gen = _prepend_1d(latest_oil_gen, 0.0)
                latest_gas_gen = _prepend_1d(latest_gas_gen, 0.0)
                latest_sec_gas = _prepend_1d(latest_sec_gas, 0.0)
                latest_oil_rate = _prepend_1d(latest_oil_rate, 0.0)
                latest_gas_rate = _prepend_1d(latest_gas_rate, 0.0)
                latest_oil_expel = _prepend_1d(latest_oil_expel, 0.0)
                latest_gas_expel = _prepend_1d(latest_gas_expel, 0.0)

            prepend_cell(dh_ret, fm_id)
            prepend_cell(dh_ext, -1)

        elif ev["type"] == "E":
            dur = ev["t_start"] - ev["t_end"]
            dh_rem = ev["h_solid_to_remove"] * (dt_ma / dur)
            while dh_rem > 1e-9 and len(h_solid) > 0:
                if h_solid[0] <= dh_rem + 1e-9:
                    dh_rem -= h_solid[0]
                    h_solid = h_solid[1:]
                    phi = phi[1:]
                    phi0 = phi0[1:]
                    beta_stress = beta_stress[1:]
                    rho_m = rho_m[1:]
                    cp_m = cp_m[1:]
                    k_m20 = k_m20[1:]
                    rad_m = rad_m[1:]
                    log10_k_ref = log10_k_ref[1:]
                    phi_ref = phi_ref[1:]
                    perm_slope = perm_slope[1:]
                    k_min = k_min[1:]
                    k_max = k_max[1:]
                    toc_arr = toc_arr[1:]
                    hi_arr = hi_arr[1:]
                    fm_id_arr = fm_id_arr[1:]
                    sigma_eff_max = sigma_eff_max[1:]
                    sig_hydro_max = sig_hydro_max[1:]
                    prev_sig_hydro = prev_sig_hydro[1:]
                    temp = temp[1:]
                    dp_comp = dp_comp[1:]
                    dp_total = dp_total[1:]
                    guo_tracker.drop_top_cell()
                    if guo_tracker_unconstrained is not None:
                        guo_tracker_unconstrained.drop_top_cell()
                    easy_ro_rem = easy_ro_rem[1:, :]
                    kerogen_rem = kerogen_rem[1:, :]
                    kerogen_prev_tr = kerogen_prev_tr[1:]
                    kerogen_prev_oil_tr = kerogen_prev_oil_tr[1:]
                    kerogen_prev_gas_tr = kerogen_prev_gas_tr[1:]
                    oil_crack_rem = oil_crack_rem[1:, :]
                    oil_crack_prev_tr = oil_crack_prev_tr[1:]
                    cum_cracked_oil = cum_cracked_oil[1:]
                    cum_sec_gas = cum_sec_gas[1:]
                    latest_tr = latest_tr[1:]
                    latest_gen = latest_gen[1:]
                    latest_gen_rate = latest_gen_rate[1:]
                    latest_expel = latest_expel[1:]
                    latest_oil_gen = latest_oil_gen[1:]
                    latest_gas_gen = latest_gas_gen[1:]
                    latest_sec_gas = latest_sec_gas[1:]
                    latest_oil_rate = latest_oil_rate[1:]
                    latest_gas_rate = latest_gas_rate[1:]
                    latest_oil_expel = latest_oil_expel[1:]
                    latest_gas_expel = latest_gas_expel[1:]
                else:
                    h_solid[0] -= dh_rem
                    dh_rem = 0.0

        n_cells = len(h_solid)
        if n_cells == 0:
            snap_depths.append(np.zeros(0))
            snap_temps.append(np.zeros(0))
            snap_ro.append(np.zeros(0))
            snap_phi.append(np.zeros(0))
            snap_op_comp.append(np.zeros(0))
            snap_op_total.append(np.zeros(0))
            snap_pp.append(np.zeros(0))
            snap_pc.append(np.zeros(0))
            snap_op_guo.append(np.zeros(0))
            snap_pp_guo.append(np.zeros(0))
            snap_pc_guo.append(np.zeros(0))
            snap_op_guo_unc.append(np.zeros(0))
            snap_pp_guo_unc.append(np.zeros(0))
            snap_pc_guo_unc.append(np.zeros(0))
            continue

        # 2. Geometry & overburden / hydrostatic stresses
        dz = h_solid / np.maximum(1.0 - phi, 0.05)
        z_bot = np.cumsum(dz)
        z_top = z_bot - dz
        z_mid = 0.5 * (z_top + z_bot)

        rho_bulk = (1.0 - phi) * rho_m + phi * consts.rho_water_ref
        d_overburden = rho_bulk * consts.gravity * dz
        sigma_v_bot = np.cumsum(d_overburden)
        sigma_v = sigma_v_bot - 0.5 * d_overburden
        p_hydro = consts.rho_water_ref * consts.gravity * z_mid
        sig_hydro = np.maximum(sigma_v - p_hydro, 0.0)
        d_sig_hydro_load = sig_hydro - prev_sig_hydro
        prev_sig_hydro = sig_hydro.copy()

        # 3. 1D Geothermal calculation (transient / steady_state / gradient / rifting)
        temp_prev = temp.copy()
        t_mode = str(config.thermal_model or "transient").lower()
        if t_mode == "gradient":
            if config.gradient_ages_ma is not None and config.gradient_values_c_per_100m is not None and len(config.gradient_ages_ma) > 0:
                g_c_per_100m = _interp_history(config.gradient_ages_ma, config.gradient_values_c_per_100m, t_curr)
            else:
                g_c_per_100m = float(config.gradient_c_per_100m)
            temp = t_surf + (g_c_per_100m / 100.0) * z_mid
            k_bulk_curr = bulk_thermal_conductivity(
                k_m20,
                phi,
                temp,
                apply_temp_correction=config.apply_sekiguchi_temp_corr,
                apply_water_temp_correction=config.apply_water_k_temp_corr,
                constants=consts,
            )
        else:
            q_eff = q_basal
            if t_mode == "rifting":
                q_present_fallback = float(get_hf_w_m2(0.0)) * 1000.0
                q_eff = float(
                    compute_rifting_heat_flow_history(
                        np.array([t_curr], dtype=float),
                        config.rifting_episodes,
                        default_base_hf_mw_m2=q_present_fallback,
                    )[0]
                ) * 1e-3
            temp, k_bulk_curr = _solve_thermal_step(
                temp_prev=temp_prev,
                dz=dz,
                phi=phi,
                rho_m=rho_m,
                cp_m=cp_m,
                k_m20=k_m20,
                rad_m=rad_m if config.include_radiogenic_heat else np.zeros_like(rad_m),
                t_surf=t_surf,
                q_basal_w_m2=q_eff,
                dt_sec=dt_sec,
                apply_temp_corr=config.apply_sekiguchi_temp_corr,
                apply_water_temp_corr=config.apply_water_k_temp_corr,
                constants=consts,
                picard_iters=config.thermal_picard_iters,
                steady_state=(t_mode == "steady_state"),
            )

        # 4. Maturity (Easy%Ro) and Kerogen Kinetics (Burnham '89)
        easy_model = EasyRoModel(0)
        easy_model.remaining = easy_ro_rem
        ro_curr = easy_model.step(temp_prev, temp, dt_ma)
        easy_ro_rem = easy_model.remaining

        ker_model = KerogenKinetics(0, preset=active_preset)
        ker_model.remaining = kerogen_rem
        ker_model.prev_tr = kerogen_prev_tr
        ker_model.prev_primary_oil_tr = kerogen_prev_oil_tr
        ker_model.prev_primary_gas_tr = kerogen_prev_gas_tr
        ker_model.oil_crack_remaining = oil_crack_rem
        ker_model.prev_oil_crack_tr = oil_crack_prev_tr
        ker_model.cum_cracked_oil = cum_cracked_oil
        ker_model.cum_sec_gas = cum_sec_gas
        kin_out = ker_model.step(
            t_start_c=temp_prev,
            t_end_c=temp,
            dt_ma=dt_ma,
            toc_wt_pct=toc_arr,
            hi_mg_g=hi_arr,
            phi=phi,
            rho_matrix=rho_m,
            expulsion_sat_threshold=expulsion_thresh,
            enable_oil_cracking=config.enable_oil_cracking,
        )
        kerogen_rem = ker_model.remaining
        kerogen_prev_tr = ker_model.prev_tr
        kerogen_prev_oil_tr = ker_model.prev_primary_oil_tr
        kerogen_prev_gas_tr = ker_model.prev_primary_gas_tr
        oil_crack_rem = ker_model.oil_crack_remaining
        oil_crack_prev_tr = ker_model.prev_oil_crack_tr
        cum_cracked_oil = ker_model.cum_cracked_oil
        cum_sec_gas = ker_model.cum_sec_gas
        latest_tr = kin_out["tr"]
        latest_gen = kin_out["gen_mg_g_toc"]
        latest_gen_rate = kin_out["gen_rate_mg_g_toc_ma"]
        latest_expel = kin_out["expelled_mg_g_toc"]
        latest_oil_gen = kin_out["oil_gen_mg_g_toc"]
        latest_gas_gen = kin_out["gas_gen_mg_g_toc"]
        latest_sec_gas = kin_out["sec_gas_mg_g_toc"]
        latest_oil_rate = kin_out["oil_gen_rate_mg_g_toc_ma"]
        latest_gas_rate = kin_out["gas_gen_rate_mg_g_toc_ma"]
        latest_oil_expel = kin_out["oil_expelled_mg_g_toc"]
        latest_gas_expel = kin_out["gas_expelled_mg_g_toc"]

        # 5. 1D Excess Pore Pressure Diffusion (pure compaction vs compaction + HC generation)
        perm = compute_permeability(phi, log10_k_ref, phi_ref, perm_slope, k_min, k_max)
        visc = water_viscosity(temp, salinity_frac=config.salinity_frac)

        sig_eff_est = np.maximum(sig_hydro - dp_total, 0.0)
        is_loading = (d_sig_hydro_load > 0.0) & (sig_eff_est >= sigma_eff_max * 0.98)

        dp_comp = _solve_pressure_step(
            dp_prev=dp_comp,
            dz=dz,
            phi=phi,
            beta_stress=beta_stress,
            perm=perm,
            visc=visc,
            d_sig_hydro_load=d_sig_hydro_load,
            is_loading=is_loading,
            hc_source_rate_s=np.zeros(n_cells, dtype=float),
            sigma_v=sigma_v,
            p_hydro=p_hydro,
            fracture_grad_ratio=config.fracture_grad_ratio,
            dt_sec=dt_sec,
            constants=consts,
        )

        hc_src = kin_out["hc_source_rate_s"] if config.include_hc_overpressure else np.zeros(n_cells, dtype=float)
        dp_total = _solve_pressure_step(
            dp_prev=dp_total,
            dz=dz,
            phi=phi,
            beta_stress=beta_stress,
            perm=perm,
            visc=visc,
            d_sig_hydro_load=d_sig_hydro_load,
            is_loading=is_loading,
            hc_source_rate_s=hc_src,
            sigma_v=sigma_v,
            p_hydro=p_hydro,
            fracture_grad_ratio=config.fracture_grad_ratio,
            dt_sec=dt_sec,
            constants=consts,
        )

        # 6. Update effective stress & irreversible porosity compaction
        active_dp = dp_total if config.couple_compaction_overpressure else np.zeros(n_cells, dtype=float)
        sig_eff_new = np.maximum(sig_hydro - active_dp, 0.0)
        sigma_eff_max = np.maximum(sigma_eff_max, sig_eff_new)
        sig_hydro_max = np.maximum(sig_hydro_max, sig_hydro)
        phi = np.where(phi0 > 1e-6, np.clip(phi0 * np.exp(-beta_stress * sigma_eff_max), 0.01, 0.90), 0.0)
        phi_nc = np.where(phi0 > 1e-6, np.clip(phi0 * np.exp(-beta_stress * sig_hydro_max), 0.01, 0.90), 0.0)

        # Recompute updated geometry after compaction step for clean snapshot recording
        dz = h_solid / np.maximum(1.0 - phi, 0.05)
        z_bot = np.cumsum(dz)
        z_top = z_bot - dz
        z_mid = 0.5 * (z_top + z_bot)
        p_hydro_curr = consts.rho_water_ref * consts.gravity * z_mid
        rho_bulk = (1.0 - phi) * rho_m + phi * consts.rho_water_ref
        d_ob = rho_bulk * consts.gravity * dz
        sigma_v_curr = np.cumsum(d_ob) - 0.5 * d_ob

        # 7. Guo Xiaowen analytical oil/gas hydrocarbon-generation overpressure evaluation
        mid_cell_by_fm: dict[str, int] = {}
        inds_by_fm: dict[str, np.ndarray] = {}
        for f_idx, fm in enumerate(retained_formations):
            inds_fm = np.where(fm_id_arr == f_idx)[0]
            if len(inds_fm) > 0:
                inds_by_fm[fm.name] = inds_fm
                mid_cell_by_fm[fm.name] = int(inds_fm[len(inds_fm) // 2])

        event_diag_cell: dict[int, int] = {}
        for ev_idx, pt in enumerate(resolved_paleo_points):
            inds_fm = inds_by_fm.get(pt.formation)
            if inds_fm is None or len(inds_fm) == 0:
                continue
            if ev_idx in event_rel_frac:
                k_pos = int(round(event_rel_frac[ev_idx] * (len(inds_fm) - 1)))
                event_diag_cell[ev_idx] = int(inds_fm[np.clip(k_pos, 0, len(inds_fm) - 1)])
            else:
                event_diag_cell[ev_idx] = int(inds_fm[len(inds_fm) // 2])

        guo_out = guo_tracker.step(
            z_mid_m=z_mid,
            phi_nc=phi_nc,
            rho_matrix_kg_m3=rho_m,
            p_hydro_mpa=p_hydro_curr * 1e-6,
            temp_c=temp,
            ro=ro_curr,
            toc_wt_pct=toc_arr,
            hi_mg_g=hi_arr,
            tr=latest_tr,
            oil_gen_mg_g_toc=latest_oil_gen,
            gas_gen_mg_g_toc=latest_gas_gen,
            sec_gas_mg_g_toc=latest_sec_gas,
            kinetic_name=active_preset.name,
            oil_fraction=active_preset.oil_fraction,
            t_prev_ma=float(t_prev),
            t_curr_ma=float(t_curr),
            fm_id_arr=fm_id_arr,
            fm_names_by_id=fm_names_by_id,
            mid_cell_by_fm=mid_cell_by_fm,
            event_diag_cell=event_diag_cell,
        )
        dp_guo_mpa = guo_out["dp_mpa"]
        pp_guo_mpa = guo_out["pp_mpa"]
        pc_guo = guo_out["pc"]

        if guo_tracker_unconstrained is not None:
            guo_unc_out = guo_tracker_unconstrained.step(
                z_mid_m=z_mid,
                phi_nc=phi_nc,
                rho_matrix_kg_m3=rho_m,
                p_hydro_mpa=p_hydro_curr * 1e-6,
                temp_c=temp,
                ro=ro_curr,
                toc_wt_pct=toc_arr,
                hi_mg_g=hi_arr,
                tr=latest_tr,
                oil_gen_mg_g_toc=latest_oil_gen,
                gas_gen_mg_g_toc=latest_gas_gen,
                sec_gas_mg_g_toc=latest_sec_gas,
                kinetic_name=active_preset.name,
                oil_fraction=active_preset.oil_fraction,
                t_prev_ma=float(t_prev),
                t_curr_ma=float(t_curr),
                fm_id_arr=fm_id_arr,
                fm_names_by_id=fm_names_by_id,
                mid_cell_by_fm=mid_cell_by_fm,
            )
            dp_guo_unc_mpa = guo_unc_out["dp_mpa"]
            pp_guo_unc_mpa = guo_unc_out["pp_mpa"]
            pc_guo_unc = guo_unc_out["pc"]
        else:
            dp_guo_unc_mpa = dp_guo_mpa
            pp_guo_unc_mpa = pp_guo_mpa
            pc_guo_unc = pc_guo

        pp_curr = p_hydro_curr + dp_total
        pc_curr = np.where(p_hydro_curr > 1e4, pp_curr / p_hydro_curr, 1.0)

        snap_depths.append(z_mid.copy())
        snap_temps.append(temp.copy())
        snap_ro.append(ro_curr.copy())
        snap_phi.append(phi.copy())
        snap_op_comp.append((dp_comp * 1e-6).copy())
        snap_op_total.append((dp_total * 1e-6).copy())
        snap_pp.append((pp_curr * 1e-6).copy())
        snap_pc.append(pc_curr.copy())
        snap_op_guo.append(dp_guo_mpa.copy())
        snap_pp_guo.append(pp_guo_mpa.copy())
        snap_pc_guo.append(pc_guo.copy())
        snap_op_guo_unc.append(dp_guo_unc_mpa.copy())
        snap_pp_guo_unc.append(pp_guo_unc_mpa.copy())
        snap_pc_guo_unc.append(pc_guo_unc.copy())

        # Record per-formation horizon traces
        for f_idx, fm in enumerate(retained_formations):
            mask = fm_id_arr == f_idx
            if not np.any(mask):
                continue
            inds = np.where(mask)[0]
            mid_i = inds[len(inds) // 2]
            trc = fm_traces_raw[fm.name]
            trc["depth_top_m"][step_idx] = z_top[inds[0]]
            trc["depth_base_m"][step_idx] = z_bot[inds[-1]]
            trc["depth_mid_m"][step_idx] = 0.5 * (z_top[inds[0]] + z_bot[inds[-1]])
            trc["temp_mid_c"][step_idx] = temp[mid_i]
            trc["ro_top"][step_idx] = ro_curr[inds[0]]
            trc["ro_mid"][step_idx] = ro_curr[mid_i]
            trc["ro_base"][step_idx] = ro_curr[inds[-1]]
            trc["tr_mid"][step_idx] = latest_tr[mid_i]
            trc["gen_mg_g_toc"][step_idx] = latest_gen[mid_i]
            trc["gen_rate_mg_g_toc_ma"][step_idx] = latest_gen_rate[mid_i]
            trc["expelled_mg_g_toc"][step_idx] = latest_expel[mid_i]
            trc["oil_gen_mg_g_toc"][step_idx] = latest_oil_gen[mid_i]
            trc["gas_gen_mg_g_toc"][step_idx] = latest_gas_gen[mid_i]
            trc["sec_gas_mg_g_toc"][step_idx] = latest_sec_gas[mid_i]
            trc["oil_gen_rate_mg_g_toc_ma"][step_idx] = latest_oil_rate[mid_i]
            trc["gas_gen_rate_mg_g_toc_ma"][step_idx] = latest_gas_rate[mid_i]
            trc["oil_expelled_mg_g_toc"][step_idx] = latest_oil_expel[mid_i]
            trc["gas_expelled_mg_g_toc"][step_idx] = latest_gas_expel[mid_i]
            trc["overpressure_comp_mpa"][step_idx] = dp_comp[mid_i] * 1e-6
            trc["overpressure_total_mpa"][step_idx] = dp_total[mid_i] * 1e-6
            trc["pore_pressure_mpa"][step_idx] = pp_curr[mid_i] * 1e-6
            trc["hydrostatic_mpa"][step_idx] = p_hydro_curr[mid_i] * 1e-6
            trc["lithostatic_mpa"][step_idx] = sigma_v_curr[mid_i] * 1e-6
            trc["pressure_coeff"][step_idx] = pc_curr[mid_i]
            trc["overpressure_guo_mpa"][step_idx] = dp_guo_mpa[mid_i]
            trc["pore_pressure_guo_mpa"][step_idx] = pp_guo_mpa[mid_i]
            trc["pressure_coeff_guo"][step_idx] = pc_guo[mid_i]
            trc["overpressure_guo_unconstrained_mpa"][step_idx] = dp_guo_unc_mpa[mid_i]
            trc["pore_pressure_guo_unconstrained_mpa"][step_idx] = pp_guo_unc_mpa[mid_i]
            trc["pressure_coeff_guo_unconstrained"][step_idx] = pc_guo_unc[mid_i]

    horizon_traces = {
        name: HorizonTrace(name=name, ages_ma=ages, **vals)
        for name, vals in fm_traces_raw.items()
    }

    thick_check = []
    for f_idx, fm in enumerate(retained_formations):
        mask = fm_id_arr == f_idx
        sim_thick = float(np.sum(dz[mask])) if np.any(mask) else 0.0
        target_thick = float(fm.present_thick_m or 0.0)
        thick_check.append({
            "formation": fm.name,
            "target_thick_m": target_thick,
            "simulated_thick_m": sim_thick,
            "diff_m": sim_thick - target_thick,
        })

    return BasinSimulationResult(
        ages_ma=ages,
        formation_names=[fm.name for fm in retained_formations],
        horizon_traces=horizon_traces,
        snapshot_depths_m=snap_depths,
        snapshot_temps_c=snap_temps,
        snapshot_ro=snap_ro,
        snapshot_phi=snap_phi,
        snapshot_op_comp_mpa=snap_op_comp,
        snapshot_op_total_mpa=snap_op_total,
        snapshot_pp_mpa=snap_pp,
        snapshot_pc=snap_pc,
        present_depth_m=z_mid,
        present_temp_c=temp,
        present_ro=ro_curr,
        present_phi=phi,
        present_k_bulk=k_bulk_curr,
        present_op_comp_mpa=dp_comp * 1e-6,
        present_op_total_mpa=dp_total * 1e-6,
        present_pp_mpa=(p_hydro_curr + dp_total) * 1e-6,
        present_hydro_mpa=p_hydro_curr * 1e-6,
        present_litho_mpa=sigma_v_curr * 1e-6,
        present_pc=np.where(p_hydro_curr > 1e4, (p_hydro_curr + dp_total) / p_hydro_curr, 1.0),
        present_formation_idx=fm_id_arr,
        present_thickness_check=thick_check,
        snapshot_op_guo_mpa=snap_op_guo,
        snapshot_pp_guo_mpa=snap_pp_guo,
        snapshot_pc_guo=snap_pc_guo,
        snapshot_op_guo_unconstrained_mpa=snap_op_guo_unc,
        snapshot_pp_guo_unconstrained_mpa=snap_pp_guo_unc,
        snapshot_pc_guo_unconstrained=snap_pc_guo_unc,
        present_op_guo_mpa=dp_guo_mpa.copy(),
        present_pp_guo_mpa=pp_guo_mpa.copy(),
        present_pc_guo=pc_guo.copy(),
        present_op_guo_unconstrained_mpa=dp_guo_unc_mpa.copy(),
        present_pp_guo_unconstrained_mpa=pp_guo_unc_mpa.copy(),
        present_pc_guo_unconstrained=pc_guo_unc.copy(),
        paleo_pressure_diagnostics=guo_tracker.finalize_diagnostics([fm.name for fm in retained_formations]),
        guo_meta=guo_tracker.build_meta_summary(),
    )


def run_1d_basin_model(
    config: BasinModelConfig,
    *,
    initial_scales: Mapping[int, float] | None = None,
    out_scales: dict[int, float] | None = None,
) -> BasinSimulationResult:
    """Run 1D coupled basin model with optional fixed-point present-day thickness calibration."""
    plan, retained_formations = _prepare_chronological_plan(config)
    scales = {
        i: float(initial_scales[i]) if (initial_scales is not None and i in initial_scales) else 1.0
        for i in range(len(retained_formations))
    }
    res = _run_forward_pass(config, plan, retained_formations, scales)

    if config.calibrate_present_thickness:
        for _ in range(max(int(config.thickness_calib_max_iter), 1)):
            max_err = 0.0
            for idx, chk in enumerate(res.present_thickness_check):
                target = float(chk["target_thick_m"])
                sim = float(chk["simulated_thick_m"])
                if sim > 0.0 and target > 0.0:
                    scales[idx] *= target / sim
                    max_err = max(max_err, abs(sim - target))
            if max_err < config.thickness_calib_tol_m:
                break
            res = _run_forward_pass(config, plan, retained_formations, scales)

    if out_scales is not None:
        out_scales.clear()
        out_scales.update(scales)
    return res
