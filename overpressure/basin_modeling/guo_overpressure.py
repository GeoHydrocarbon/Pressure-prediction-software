"""Guo Xiaowen (郭小文) quantitative oil- and gas-generation overpressure models.

Implements the complete analytical and episodic-expulsion formulations from:
- Chapter 2: Quantitative evaluation model of overpressure caused by oil generation
  (Type I kerogen; pre-expulsion Eq. 2-23 and post-expulsion Eqs. 2-24 to 2-29).
- Chapter 4: Quantitative evaluation model of overpressure caused by gas generation
  (Type III / mixed kerogen and secondary oil-to-gas cracking; dissolved gas Eqs. 4-8 to 4-13,
  Standing 1952 gas compressibility factor Eqs. 4-15 to 4-17, closed-form quadratic Eq. 4-24,
  and episodic fracturing/recharging Case A Eqs. 4-25 to 4-40 & Case B Eqs. 4-41 to 4-49).

All core equations operate in consistent (g, cm^3, MPa, K) units per 1 cm^3 of bulk source rock.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping
import math

import numpy as np


GUO_MODEL_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "自动按干酪根类型匹配（Ⅰ型生油 / Ⅱ·Ⅲ型及裂解生气）"),
    ("oil", "强制使用第二章：生油增压模型（Ⅰ型）"),
    ("gas_unified", "强制使用第四章：油气统一生气增压模型（Ⅲ型/裂解）"),
)

GUO_EXPULSION_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("keep_porosity", "幕式排烃 · 情形 A：排烃后孔隙度保持不变（默认开启）"),
    ("compact_closure", "幕式排烃 · 情形 B：排烃后上覆压实闭合干酪根消耗空间"),
    ("none", "不触发幕式破裂排烃（仅残留系数 α/β 控制）"),
)

GUO_RECLOSING_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("pressure_coeff", "按再封闭压力系数 PC_再封闭（推荐，默认 1.2，随埋深缩放）"),
    ("fixed_dp", "按固定残余超压 ΔP_排 (MPa)"),
)

GUO_POROSITY_SOURCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("normal_compaction", "使用当前 1D 盆模正常压实孔隙度"),
    ("reciprocal", "使用论文倒数压实模型 (φ0=0.62, K=2.4/km)"),
)

PALEO_PRESSURE_KIND_CHOICES: tuple[tuple[str, str], ...] = (
    ("pp", "孔隙压力 Pp (MPa)"),
    ("dp", "超压 ΔP (MPa)"),
    ("pc", "压力系数 PC"),
)

PALEO_PRESSURE_ROLE_CHOICES: tuple[tuple[str, str], ...] = (
    ("calibration", "仅标定对比"),
    ("tectonic_expulsion", "构造排烃泄压"),
)

TECTONIC_PHASE_STRATEGY_CHOICES: tuple[tuple[str, str], ...] = (
    ("gas_first", "气优先排出（默认）"),
    ("proportional", "油气按体积比例同排"),
    ("free_gas_only", "仅排游离气"),
)

TECTONIC_POROSITY_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "自动（埋藏继承 / 抬升保持孔隙）"),
    ("keep_porosity", "情形 A：孔隙度不变"),
    ("compact_closure", "情形 B：压实闭合"),
)


@dataclass
class PaleoPressurePoint:
    """Measured paleo-pressure (e.g. calcite-vein fluid inclusion) or tectonic expulsion constraint."""

    formation: str
    age_ma: float
    value: float
    value_kind: str = "pp"                # 'pp' | 'dp' | 'pc'
    role: str = "calibration"             # 'calibration' | 'tectonic_expulsion'
    depth_m: float | None = None          # Optional present-day (0 Ma) TVD sample depth (m)
    end_age_ma: float | None = None       # None = instant event; < age_ma = window [age_ma, end_age_ma]
    phase_strategy: str = "gas_first"     # 'gas_first' | 'proportional' | 'free_gas_only'
    porosity_mode: str = "auto"           # 'auto' | 'keep_porosity' | 'compact_closure'
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PaleoPressurePoint":
        if not isinstance(data, Mapping):
            raise ValueError("古压力约束点必须为字典格式。")
        fm = str(data.get("formation") or "").strip()
        age = max(float(data.get("age_ma", 0.0)), 0.0)
        val = float(data.get("value", 0.0))
        kind = str(data.get("value_kind") or "pp").strip().lower()
        if kind not in ("pp", "dp", "pc"):
            kind = "pp"
        role = str(data.get("role") or "calibration").strip().lower()
        if role not in ("calibration", "tectonic_expulsion"):
            role = "calibration"
        raw_depth = data.get("depth_m")
        if raw_depth is None or (isinstance(raw_depth, str) and not raw_depth.strip()):
            depth_val: float | None = None
        else:
            depth_val = max(float(raw_depth), 0.0)
        raw_end = data.get("end_age_ma")
        end_age: float | None
        if raw_end is None or (isinstance(raw_end, str) and not raw_end.strip()):
            end_age = None
        else:
            end_age = max(float(raw_end), 0.0)
            if end_age > age:
                age, end_age = end_age, age
            if abs(age - end_age) < 1e-6:
                end_age = None
        phase = str(data.get("phase_strategy") or "gas_first").strip().lower()
        if phase not in ("gas_first", "proportional", "free_gas_only"):
            phase = "gas_first"
        pmode = str(data.get("porosity_mode") or "auto").strip().lower()
        if pmode not in ("auto", "keep_porosity", "compact_closure"):
            pmode = "auto"
        note = str(data.get("note") or "").strip()
        return cls(
            formation=fm,
            age_ma=age,
            value=val,
            value_kind=kind,
            role=role,
            depth_m=depth_val,
            end_age_ma=end_age,
            phase_strategy=phase,
            porosity_mode=pmode,
            note=note,
        )

    def target_overpressure_mpa(self, ph_mpa: float) -> float:
        """Convert this constraint value into excess pore pressure Delta P >= 0 (MPa)."""
        if self.value_kind == "dp":
            return max(float(self.value), 0.0)
        if self.value_kind == "pc":
            return max((float(self.value) - 1.0) * max(ph_mpa, 0.0), 0.0)
        # Default: total pore pressure Pp (MPa)
        return max(float(self.value) - max(ph_mpa, 0.0), 0.0)

    def target_pore_pressure_mpa(self, ph_mpa: float) -> float:
        return max(ph_mpa, 0.0) + self.target_overpressure_mpa(ph_mpa)

    def is_window(self) -> bool:
        return self.end_age_ma is not None and (self.age_ma - self.end_age_ma) > 1e-6


@dataclass
class GuoOverpressureParams:
    """Configurable physical and expulsion parameters for Prof. Guo's HC overpressure models."""

    enabled: bool = True
    mode: str = "auto"                        # 'auto' | 'oil' | 'gas_unified'
    oil_retention_alpha: float = 1.0          # Ch2 alpha in (0, 1]
    gas_retention_beta: float = 1.0           # Ch4 beta in (0, 1]
    kerogen_density_type1: float = 1200.0     # kg/m^3 (Ch2 Type I)
    kerogen_density_type2: float = 1350.0     # kg/m^3 (Type II intermediate)
    kerogen_density_type3: float = 1550.0     # kg/m^3 (Ch4 Type III)
    kerogen_compressibility: float = 1.4e-3   # C_k, MPa^-1 (DuBow, 1984)
    oil_density: float = 900.0                # rho_o at surface, kg/m^3 (McCain, 1990)
    oil_compressibility: float = 2.2e-3       # C_o, MPa^-1 (McCain, 1990)
    water_density: float = 1030.0             # rho_w, kg/m^3
    water_compressibility: float = 0.44e-3    # C_w, MPa^-1 (Amyx, 1960)
    gas_density_std: float = 0.6773           # rho_g at 0.1 MPa, 293 K, kg/m^3
    gas_critical_temp_k: float = 190.4        # T_c for methane, K
    gas_solubility_oil: float = 0.102         # S_go, g gas / g oil
    gas_solubility_water: float = 0.0026      # S_gw, g gas / g water
    om_toc_factor: float = 1.0                # M_k = (1 - phi) * rho_matrix * TOC * om_toc_factor
    porosity_source: str = "normal_compaction"  # 'normal_compaction' | 'reciprocal'
    reciprocal_phi0: float = 0.62
    reciprocal_k_per_km: float = 2.4
    expulsion_mode: str = "keep_porosity"     # 'keep_porosity' | 'compact_closure' | 'none'
    fracture_pressure_coeff: float = 2.0      # Hydraulic fracture trigger PC (user-configurable, default 2.0)
    reclosing_mode: str = "pressure_coeff"    # 'pressure_coeff' | 'fixed_dp'
    reclosing_pressure_coeff: float = 1.2     # Reclosing PC after fracturing expulsion (user-configurable, default 1.2)
    post_expulsion_dp_mpa: float = 0.0        # Residual overpressure after expulsion (MPa, used when reclosing_mode='fixed_dp')
    use_oil_hydrostatic_compression: bool = True  # Include (1 - Ph * Co) in Ch2 Eq. (2-23)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "GuoOverpressureParams":
        defaults = cls()
        if not isinstance(data, Mapping):
            return defaults
        kwargs: dict[str, Any] = {}
        for f_name, default_val in asdict(defaults).items():
            if f_name not in data or data[f_name] is None:
                kwargs[f_name] = default_val
            elif isinstance(default_val, bool):
                kwargs[f_name] = bool(data[f_name])
            elif isinstance(default_val, float):
                kwargs[f_name] = float(data[f_name])
            elif isinstance(default_val, str):
                kwargs[f_name] = str(data[f_name])
            else:
                kwargs[f_name] = data[f_name]
        # Backward compatibility: legacy dict explicitly setting post_expulsion_dp_mpa > 0 without reclosing_mode
        if (
            "reclosing_mode" not in data
            and "reclosing_pressure_coeff" not in data
            and "post_expulsion_dp_mpa" in data
            and data.get("post_expulsion_dp_mpa") is not None
            and float(data["post_expulsion_dp_mpa"]) > 0.0
        ):
            kwargs["reclosing_mode"] = "fixed_dp"
        # Guard enum & numerical bounds
        if kwargs["mode"] not in ("auto", "oil", "gas_unified"):
            kwargs["mode"] = "auto"
        if kwargs["expulsion_mode"] not in ("none", "keep_porosity", "compact_closure"):
            kwargs["expulsion_mode"] = "keep_porosity"
        if kwargs["reclosing_mode"] not in ("pressure_coeff", "fixed_dp"):
            kwargs["reclosing_mode"] = "pressure_coeff"
        if kwargs["porosity_source"] not in ("normal_compaction", "reciprocal"):
            kwargs["porosity_source"] = "normal_compaction"
        kwargs["oil_retention_alpha"] = float(np.clip(kwargs["oil_retention_alpha"], 1e-3, 1.0))
        kwargs["gas_retention_beta"] = float(np.clip(kwargs["gas_retention_beta"], 1e-3, 1.0))
        kwargs["fracture_pressure_coeff"] = max(float(kwargs["fracture_pressure_coeff"]), 1.05)
        kwargs["reclosing_pressure_coeff"] = float(
            np.clip(kwargs["reclosing_pressure_coeff"], 1.0, max(kwargs["fracture_pressure_coeff"] - 0.01, 1.0))
        )
        kwargs["post_expulsion_dp_mpa"] = max(float(kwargs["post_expulsion_dp_mpa"]), 0.0)
        kwargs["om_toc_factor"] = float(np.clip(kwargs["om_toc_factor"], 0.5, 2.0))
        return cls(**kwargs)


def reciprocal_compaction_porosity(
    depth_m: np.ndarray | float,
    phi0: float = 0.62,
    k_per_km: float = 2.4,
) -> np.ndarray | float:
    """Falvey & Middleton (1981) reciprocal compaction law: 1/phi = 1/phi0 + K * Z(km)."""
    z_km = np.maximum(np.asarray(depth_m, dtype=float), 0.0) / 1000.0
    phi = 1.0 / (1.0 / max(float(phi0), 1e-4) + max(float(k_per_km), 0.0) * z_km)
    phi = np.clip(phi, 0.005, 0.90)
    return float(phi) if np.ndim(depth_m) == 0 else phi


def standing_z_coefficients(temp_k: float, tc_k: float = 190.4) -> tuple[float, float]:
    """Standing (1952) fitted linear Z-factor coefficients a(T), b(T) from Ch4 Eqs. (4-16)-(4-17)."""
    tr = float(np.clip(temp_k / max(tc_k, 50.0), 1.4, 3.3))
    a = 0.0218 * tr * tr - 0.1245 * tr + 0.2091
    b = -0.2315 * tr * tr + 1.333 * tr - 1.0634
    return max(a, 1e-5), max(b, 0.05)


def standing_z_factor(pressure_mpa: float, temp_k: float, tc_k: float = 190.4) -> float:
    """Standing (1952) natural gas compressibility factor Z_D = 0.2173 * a * P_total + b (Ch4 Eq. 4-15)."""
    a, b = standing_z_coefficients(temp_k, tc_k=tc_k)
    return max(0.2173 * a * max(pressure_mpa, 0.1) + b, 0.1)


def resolve_kerogen_density_g_cm3(
    kinetic_name: str,
    oil_fraction: float,
    params: GuoOverpressureParams,
) -> float:
    """Select kerogen density (g/cm^3) from kerogen type (I: 1.20, II: 1.35, III: 1.55)."""
    low = (kinetic_name or "").lower()
    if "iii" in low or "3" in low or oil_fraction <= 0.35:
        return params.kerogen_density_type3 * 1e-3
    if "ii" in low or "2" in low or oil_fraction < 0.80:
        return params.kerogen_density_type2 * 1e-3
    return params.kerogen_density_type1 * 1e-3


def select_guo_model_kind(
    kinetic_name: str,
    oil_fraction: float,
    ro: float,
    sec_gas_mg_g_toc: float,
    params: GuoOverpressureParams,
    total_hc_mg_g_toc: float = 0.0,
) -> str:
    """Choose 'oil' (Ch2) or 'gas_unified' (Ch4) according to user mode and kerogen state."""
    if params.mode in ("oil", "gas_unified"):
        return params.mode
    low = (kinetic_name or "").lower()
    is_type1 = (
        ("type i" in low and "type ii" not in low and "type iii" not in low)
        or ("i型" in low and "ii型" not in low and "iii型" not in low)
        or oil_fraction >= 0.85
    )
    sec_frac = sec_gas_mg_g_toc / max(total_hc_mg_g_toc, 1e-6) if total_hc_mg_g_toc > 1e-6 else 0.0
    if is_type1 and sec_frac <= 0.05 and ro < 1.25:
        return "oil"
    return "gas_unified"


def guo_oil_overpressure_pre_expulsion(
    hi_mg_g: float,
    tr: float,
    mk_g_cm3: float,
    phi_nc: float,
    ph_mpa: float,
    *,
    alpha: float = 1.0,
    rho_k_g_cm3: float = 1.20,
    rho_o_g_cm3: float = 0.90,
    cw_per_mpa: float = 0.44e-3,
    ck_per_mpa: float = 1.4e-3,
    co_per_mpa: float = 2.2e-3,
    use_ph_compression: bool = True,
) -> float:
    """Chapter 2 pre-expulsion oil-generation overpressure Delta P (MPa), Eq. (2-23)."""
    if hi_mg_g <= 0.0 or tr <= 0.0 or mk_g_cm3 <= 0.0 or alpha <= 0.0:
        return 0.0
    a_hi = hi_mg_g * 1e-3
    af = float(np.clip(a_hi * tr, 0.0, 1.0))
    d_ratio = rho_k_g_cm3 / max(rho_o_g_cm3, 1e-6)
    ph_term = (1.0 - ph_mpa * co_per_mpa) if use_ph_compression else 1.0
    ph_term = max(ph_term, 0.1)
    num = af * mk_g_cm3 * (alpha * d_ratio * ph_term - 1.0)
    den = (
        cw_per_mpa * phi_nc * rho_k_g_cm3
        + (1.0 - af) * ck_per_mpa * mk_g_cm3
        + alpha * af * mk_g_cm3 * d_ratio * co_per_mpa
    )
    if den <= 1e-18 or num <= 0.0:
        return 0.0
    return float(num / den)


def guo_oil_overpressure_post_expulsion(
    hi_mg_g: float,
    tr: float,
    tr_exp: float,
    mo_res_g_cm3: float,
    mk_g_cm3: float,
    phi_nc: float,
    ph_mpa: float,
    *,
    expulsion_case: str = "keep_porosity",
    alpha: float = 1.0,
    rho_k_g_cm3: float = 1.20,
    rho_o_g_cm3: float = 0.90,
    cw_per_mpa: float = 0.44e-3,
    ck_per_mpa: float = 1.4e-3,
    co_per_mpa: float = 2.2e-3,
    use_ph_compression: bool = True,
) -> float:
    """Chapter 2 post-expulsion oil-generation overpressure Delta P (MPa), Eqs. (2-25, 2-27, 2-29)."""
    if hi_mg_g <= 0.0 or mk_g_cm3 <= 0.0:
        return 0.0
    a_hi = hi_mg_g * 1e-3
    af = float(np.clip(a_hi * tr, 0.0, 1.0))
    dtr = max(tr - tr_exp, 0.0)
    m2 = max(mo_res_g_cm3, 0.0) + alpha * a_hi * mk_g_cm3 * dtr
    d_ratio = rho_k_g_cm3 / max(rho_o_g_cm3, 1e-6)
    ph_term = max((1.0 - ph_mpa * co_per_mpa) if use_ph_compression else 1.0, 0.1)

    if expulsion_case == "compact_closure":
        # Eq. (2-29): overburden compaction closed previously consumed kerogen space
        k_space_mass = a_hi * dtr * mk_g_cm3
    else:
        # Eq. (2-27): porosity unchanged after expulsion
        k_space_mass = af * mk_g_cm3

    num = d_ratio * m2 * ph_term - k_space_mass
    den = (
        cw_per_mpa * phi_nc * rho_k_g_cm3
        + (1.0 - af) * ck_per_mpa * mk_g_cm3
        + d_ratio * co_per_mpa * m2
    )
    if den <= 1e-18 or num <= 0.0:
        return 0.0
    return float(num / den)


def _solve_guo_gas_quadratic(
    mo_ret_g_cm3: float,
    mg_free_g_cm3: float,
    k_space_vol_cm3: float,
    af: float,
    mk_g_cm3: float,
    phi_nc: float,
    ph_mpa: float,
    temp_k: float,
    *,
    rho_k_g_cm3: float = 1.55,
    rho_o_g_cm3: float = 0.90,
    rho_g_g_cm3: float = 0.6773e-3,
    cw_per_mpa: float = 0.44e-3,
    ck_per_mpa: float = 1.4e-3,
    co_per_mpa: float = 2.2e-3,
    tc_k: float = 190.4,
) -> float:
    """Solve A*(Ph + P)^2 - B*(Ph + P) - C = 0 for overpressure P >= 0 (Ch4 Eqs. 4-20~4-24)."""
    mo = max(mo_ret_g_cm3, 0.0)
    mgr = max(mg_free_g_cm3, 0.0)
    if mo <= 1e-15 and mgr <= 1e-15:
        return 0.0

    a_z, b_z = standing_z_coefficients(temp_k, tc_k=tc_k)
    # Exact constants from P0/(T0*Z0) = 0.1 / 293.0 = 3.412969e-4 and 0.2173 * 0.1 / 293.0 = 7.416382e-5
    c_linear = (0.2173 * 0.1 / 293.0) * a_z * mgr * temp_k / max(rho_g_g_cm3, 1e-9)
    c_const = (0.1 / 293.0) * b_z * mgr * temp_k / max(rho_g_g_cm3, 1e-9)

    vk1 = mk_g_cm3 / max(rho_k_g_cm3, 1e-6)
    comp_wk = cw_per_mpa * phi_nc + max(1.0 - af, 0.0) * ck_per_mpa * vk1

    a_coef = comp_wk + co_per_mpa * mo / max(rho_o_g_cm3, 1e-6)
    b_coef = comp_wk * ph_mpa + c_linear - max(k_space_vol_cm3, 0.0) + mo / max(rho_o_g_cm3, 1e-6)
    c_coef = c_const

    if a_coef <= 1e-18:
        return 0.0

    disc = b_coef * b_coef + 4.0 * a_coef * c_coef
    if disc < 0.0:
        return 0.0
    p_total = (b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    return float(max(p_total - ph_mpa, 0.0))


def guo_gas_overpressure_pre_expulsion(
    hi_mg_g: float,
    tr: float,
    mo_gen_g_cm3: float,
    mg_gen_g_cm3: float,
    mk_g_cm3: float,
    phi_nc: float,
    ph_mpa: float,
    temp_c: float,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    rho_k_g_cm3: float = 1.55,
    rho_o_g_cm3: float = 0.90,
    rho_w_g_cm3: float = 1.03,
    rho_g_g_cm3: float = 0.6773e-3,
    cw_per_mpa: float = 0.44e-3,
    ck_per_mpa: float = 1.4e-3,
    co_per_mpa: float = 2.2e-3,
    sgo_g_g: float = 0.102,
    sgw_g_g: float = 0.0026,
    tc_k: float = 190.4,
) -> float:
    """Chapter 4 pre-expulsion unified oil+gas overpressure P (MPa), Eqs. (4-8)-(4-24)."""
    if hi_mg_g <= 0.0 or tr <= 0.0 or mk_g_cm3 <= 0.0:
        return 0.0
    mo_eff = max(alpha * mo_gen_g_cm3, 0.0)
    mgs = mo_eff * max(sgo_g_g, 0.0) + phi_nc * rho_w_g_cm3 * max(sgw_g_g, 0.0)
    mgr = max(0.0, beta * (max(mg_gen_g_cm3, 0.0) - mgs))
    af = float(np.clip((hi_mg_g * 1e-3) * tr, 0.0, 1.0))
    k_space_vol = (max(mo_gen_g_cm3, 0.0) + max(mg_gen_g_cm3, 0.0)) / max(rho_k_g_cm3, 1e-6)
    return _solve_guo_gas_quadratic(
        mo_ret_g_cm3=mo_eff,
        mg_free_g_cm3=mgr,
        k_space_vol_cm3=k_space_vol,
        af=af,
        mk_g_cm3=mk_g_cm3,
        phi_nc=phi_nc,
        ph_mpa=ph_mpa,
        temp_k=temp_c + 273.15,
        rho_k_g_cm3=rho_k_g_cm3,
        rho_o_g_cm3=rho_o_g_cm3,
        rho_g_g_cm3=rho_g_g_cm3,
        cw_per_mpa=cw_per_mpa,
        ck_per_mpa=ck_per_mpa,
        co_per_mpa=co_per_mpa,
        tc_k=tc_k,
    )


def guo_gas_overpressure_post_expulsion(
    hi_mg_g: float,
    tr: float,
    mo_gen_g_cm3: float,
    mg_gen_g_cm3: float,
    mo_gen_exp_g_cm3: float,
    mg_gen_exp_g_cm3: float,
    mo_res_g_cm3: float,
    mg_res_g_cm3: float,
    mk_g_cm3: float,
    phi_nc: float,
    ph_mpa: float,
    temp_c: float,
    *,
    expulsion_case: str = "keep_porosity",
    alpha: float = 1.0,
    beta: float = 1.0,
    rho_k_g_cm3: float = 1.55,
    rho_o_g_cm3: float = 0.90,
    rho_g_g_cm3: float = 0.6773e-3,
    cw_per_mpa: float = 0.44e-3,
    ck_per_mpa: float = 1.4e-3,
    co_per_mpa: float = 2.2e-3,
    tc_k: float = 190.4,
) -> float:
    """Chapter 4 post-expulsion unified oil+gas overpressure P' (MPa), Eqs. (4-31)-(4-49)."""
    if hi_mg_g <= 0.0 or mk_g_cm3 <= 0.0:
        return 0.0
    # Account for both new generation and secondary oil cracking reducing residual oil
    if mo_gen_g_cm3 >= mo_gen_exp_g_cm3:
        mo2 = max(mo_res_g_cm3, 0.0) + alpha * (mo_gen_g_cm3 - mo_gen_exp_g_cm3)
    else:
        ratio = max(mo_gen_g_cm3, 0.0) / max(mo_gen_exp_g_cm3, 1e-12)
        mo2 = max(mo_res_g_cm3 * ratio, 0.0)

    dmg = max(mg_gen_g_cm3 - mg_gen_exp_g_cm3, 0.0)
    mg2 = max(mg_res_g_cm3, 0.0) + beta * dmg

    af = float(np.clip((hi_mg_g * 1e-3) * tr, 0.0, 1.0))
    m_hc_now = max(mo_gen_g_cm3, 0.0) + max(mg_gen_g_cm3, 0.0)
    m_hc_exp = max(mo_gen_exp_g_cm3, 0.0) + max(mg_gen_exp_g_cm3, 0.0)

    if expulsion_case == "compact_closure":
        # Eq. (4-48): overburden compaction closed previously consumed kerogen volume
        k_space_vol = max(m_hc_now - m_hc_exp, 0.0) / max(rho_k_g_cm3, 1e-6)
    else:
        # Eq. (4-38): porosity unchanged after expulsion
        k_space_vol = m_hc_now / max(rho_k_g_cm3, 1e-6)

    return _solve_guo_gas_quadratic(
        mo_ret_g_cm3=mo2,
        mg_free_g_cm3=mg2,
        k_space_vol_cm3=k_space_vol,
        af=af,
        mk_g_cm3=mk_g_cm3,
        phi_nc=phi_nc,
        ph_mpa=ph_mpa,
        temp_k=temp_c + 273.15,
        rho_k_g_cm3=rho_k_g_cm3,
        rho_o_g_cm3=rho_o_g_cm3,
        rho_g_g_cm3=rho_g_g_cm3,
        cw_per_mpa=cw_per_mpa,
        ck_per_mpa=ck_per_mpa,
        co_per_mpa=co_per_mpa,
        tc_k=tc_k,
    )


class GuoOverpressureTracker:
    """Stateful per-cell tracker integrating Prof. Guo's oil/gas models across geological time."""

    def __init__(
        self,
        n_cells: int,
        params: GuoOverpressureParams | None = None,
        paleo_points: list[PaleoPressurePoint] | None = None,
        apply_tectonic_constraints: bool = True,
    ):
        self.params = params or GuoOverpressureParams()
        self.paleo_points: list[PaleoPressurePoint] = list(paleo_points or [])
        self.apply_tectonic_constraints: bool = bool(apply_tectonic_constraints)
        self._next_uid: int = int(n_cells)
        self.cell_uids = np.arange(n_cells, dtype=np.int64)
        self.has_expelled = np.zeros(n_cells, dtype=bool)
        self.expulsion_count = np.zeros(n_cells, dtype=np.int32)
        self.tr_exp = np.zeros(n_cells, dtype=float)
        self.mo_gen_exp = np.zeros(n_cells, dtype=float)
        self.mg_gen_exp = np.zeros(n_cells, dtype=float)
        self.mo_res = np.zeros(n_cells, dtype=float)
        self.mg_res = np.zeros(n_cells, dtype=float)
        self.last_expulsion_case: list[str] = ["keep_porosity"] * n_cells
        self.prev_z_mid_m = np.full(n_cells, np.nan, dtype=float)
        self._consumed_events: set[tuple[int, int]] = set()
        self.event_diagnostics: dict[int, dict[str, Any]] = {}
        self.used_model_kinds: set[str] = set()
        self.auto_fracture_expulsion_hits: int = 0

    def build_meta_summary(self) -> dict[str, Any]:
        """Return compact run metadata describing the active Guo model branch and expulsion thresholds."""
        p = self.params
        return {
            "enabled": bool(p.enabled),
            "mode": str(p.mode),
            "used_kinds": sorted(self.used_model_kinds),
            "expulsion_mode": str(p.expulsion_mode),
            "fracture_pressure_coeff": float(p.fracture_pressure_coeff),
            "reclosing_mode": str(p.reclosing_mode),
            "reclosing_pressure_coeff": float(p.reclosing_pressure_coeff),
            "post_expulsion_dp_mpa": float(p.post_expulsion_dp_mpa),
            "auto_fracture_expulsion_hits": int(self.auto_fracture_expulsion_hits),
        }

    def prepend_deposited(self, n_new: int) -> None:
        """Prepend freshly deposited surface cells (matches solver top-to-bottom indexing)."""
        if n_new <= 0:
            return
        new_uids = np.arange(self._next_uid, self._next_uid + n_new, dtype=np.int64)
        self._next_uid += n_new
        self.cell_uids = np.concatenate([new_uids, self.cell_uids])
        self.has_expelled = np.concatenate([np.zeros(n_new, dtype=bool), self.has_expelled])
        self.expulsion_count = np.concatenate([np.zeros(n_new, dtype=np.int32), self.expulsion_count])
        self.tr_exp = np.concatenate([np.zeros(n_new, dtype=float), self.tr_exp])
        self.mo_gen_exp = np.concatenate([np.zeros(n_new, dtype=float), self.mo_gen_exp])
        self.mg_gen_exp = np.concatenate([np.zeros(n_new, dtype=float), self.mg_gen_exp])
        self.mo_res = np.concatenate([np.zeros(n_new, dtype=float), self.mo_res])
        self.mg_res = np.concatenate([np.zeros(n_new, dtype=float), self.mg_res])
        self.last_expulsion_case = (["keep_porosity"] * n_new) + self.last_expulsion_case
        self.prev_z_mid_m = np.concatenate([np.full(n_new, np.nan, dtype=float), self.prev_z_mid_m])

    def drop_top_cell(self) -> None:
        """Remove shallowest cell (index 0) during erosion."""
        if len(self.has_expelled) == 0:
            return
        self.cell_uids = self.cell_uids[1:]
        self.has_expelled = self.has_expelled[1:]
        self.expulsion_count = self.expulsion_count[1:]
        self.tr_exp = self.tr_exp[1:]
        self.mo_gen_exp = self.mo_gen_exp[1:]
        self.mg_gen_exp = self.mg_gen_exp[1:]
        self.mo_res = self.mo_res[1:]
        self.mg_res = self.mg_res[1:]
        self.last_expulsion_case = self.last_expulsion_case[1:]
        self.prev_z_mid_m = self.prev_z_mid_m[1:]

    def slice_mask(self, keep_mask: np.ndarray) -> None:
        """Filter cells after erosion removes top sublayers."""
        self.cell_uids = self.cell_uids[keep_mask]
        self.has_expelled = self.has_expelled[keep_mask]
        self.expulsion_count = self.expulsion_count[keep_mask]
        self.tr_exp = self.tr_exp[keep_mask]
        self.mo_gen_exp = self.mo_gen_exp[keep_mask]
        self.mg_gen_exp = self.mg_gen_exp[keep_mask]
        self.mo_res = self.mo_res[keep_mask]
        self.mg_res = self.mg_res[keep_mask]
        self.last_expulsion_case = [c for c, keep in zip(self.last_expulsion_case, keep_mask) if keep]
        self.prev_z_mid_m = self.prev_z_mid_m[keep_mask]

    def _current_retained_masses(
        self,
        i: int,
        kind: str,
        hi_i: float,
        tr_i: float,
        mk_i: float,
        phi_i: float,
        mo_i: float,
        mg_i: float,
        rho_w: float,
    ) -> tuple[float, float]:
        """Return current retained liquid oil mass and retained free gas mass (g/cm^3) before expulsion."""
        p = self.params
        if kind == "oil":
            a_hi = hi_i * 1e-3
            if not self.has_expelled[i]:
                mo_cur = p.oil_retention_alpha * a_hi * tr_i * mk_i
            else:
                mo_cur = max(float(self.mo_res[i]), 0.0) + p.oil_retention_alpha * a_hi * mk_i * max(tr_i - float(self.tr_exp[i]), 0.0)
            return max(mo_cur, 0.0), 0.0

        if not self.has_expelled[i]:
            mo_cur = max(p.oil_retention_alpha * mo_i, 0.0)
            mgs = mo_cur * max(p.gas_solubility_oil, 0.0) + phi_i * rho_w * max(p.gas_solubility_water, 0.0)
            mg_cur = max(0.0, p.gas_retention_beta * (max(mg_i, 0.0) - mgs))
            return mo_cur, mg_cur

        if mo_i >= self.mo_gen_exp[i]:
            mo_cur = max(float(self.mo_res[i]), 0.0) + p.oil_retention_alpha * (mo_i - float(self.mo_gen_exp[i]))
        else:
            ratio = max(mo_i, 0.0) / max(float(self.mo_gen_exp[i]), 1e-12)
            mo_cur = max(float(self.mo_res[i]) * ratio, 0.0)
        mg_cur = max(float(self.mg_res[i]), 0.0) + p.gas_retention_beta * max(mg_i - float(self.mg_gen_exp[i]), 0.0)
        return mo_cur, mg_cur

    def _apply_expulsion_reset(
        self,
        *,
        i: int,
        kind: str,
        p_x: float,
        p_exp: float,
        expulsion_case: str,
        phase_strategy: str,
        hi_i: float,
        tr_i: float,
        af_i: float,
        mk_i: float,
        phi_i: float,
        ph_i: float,
        temp_i: float,
        ro_i: float,
        mo_i: float,
        mg_i: float,
        rho_k: float,
        rho_o: float,
        rho_w: float,
        rho_g: float,
        is_tectonic: bool = False,
    ) -> tuple[float, float, float]:
        """Reset cell residual oil/gas masses after hydraulic or tectonic expulsion.

        Returns (actual_post_dp_mpa, expelled_oil_g_cm3, expelled_gas_g_cm3).
        """
        p = self.params
        mo_pre, mg_pre = self._current_retained_masses(i, kind, hi_i, tr_i, mk_i, phi_i, mo_i, mg_i, rho_w)
        vk1 = mk_i / max(rho_k, 1e-6)
        comp_wk = p.water_compressibility * phi_i + max(1.0 - af_i, 0.0) * p.kerogen_compressibility * vk1
        denom_o = max(1.0 - (ph_i + p_exp) * p.oil_compressibility, 0.1)
        actual_dp = p_exp

        if kind == "oil":
            if expulsion_case == "compact_closure":
                vo_exp = comp_wk * p_exp
            else:
                vo_exp = comp_wk * p_exp + af_i * vk1
            mo1 = min(mo_pre, max(vo_exp * rho_o / denom_o, 0.0))
            mg1 = 0.0
        else:
            td_k = temp_i + 273.15
            zd_exp = standing_z_factor(ph_i + p_exp, td_k, tc_k=p.gas_critical_temp_k)
            zd_pre = standing_z_factor(ph_i + p_x, td_k, tc_k=p.gas_critical_temp_k)
            vo_pre = max(mo_pre * max(1.0 - (ph_i + p_x) * p.oil_compressibility, 0.1) / rho_o, 0.0)
            vg_pre = max((mg_pre * td_k * zd_pre) / max(2930.0 * rho_g * (ph_i + p_x), 1e-9), 0.0)

            if expulsion_case == "compact_closure":
                v_avail = comp_wk * p_exp
                if not is_tectonic:
                    # Ch4 Eqs. (4-41)-(4-45): Ro >= 2.0% -> gas+water; Ro < 2.0% -> oil+water
                    if ro_i >= 2.0:
                        vo1, vg1 = 0.0, v_avail
                    else:
                        vo1, vg1 = min(vo_pre, v_avail), 0.0
                else:
                    # Tectonic partial release under closure: respect user phase strategy & Ro>=2 criterion
                    if ro_i >= 2.0 or vo_pre <= 1e-15:
                        vo1, vg1 = 0.0, v_avail
                    elif phase_strategy == "proportional":
                        tot_v = max(vo_pre + vg_pre, 1e-15)
                        scale = min(v_avail / tot_v, 1.0)
                        vo1, vg1 = vo_pre * scale, vg_pre * scale
                    elif phase_strategy == "free_gas_only":
                        vo1 = vo_pre
                        vg1 = max(v_avail - vo1, 0.0)
                    else:  # gas_first
                        vo1 = min(vo_pre, v_avail)
                        vg1 = max(v_avail - vo1, 0.0)
            else:
                # Case A: porosity unchanged
                k_vol = (mo_i + mg_i) / max(rho_k, 1e-6)
                v_avail = comp_wk * p_exp + k_vol
                if phase_strategy == "proportional":
                    tot_v = max(vo_pre + vg_pre, 1e-15)
                    scale = min(v_avail / tot_v, 1.0)
                    vo1, vg1 = vo_pre * scale, vg_pre * scale
                elif phase_strategy == "free_gas_only":
                    vo1 = vo_pre
                    vg1 = max(v_avail - vo1, 0.0)
                else:  # gas_first (Ch4 default: gas escapes preferentially)
                    vo1 = min(vo_pre, v_avail)
                    vg1 = max(v_avail - vo1, 0.0)

            mo1 = min(mo_pre, max(vo1 * rho_o / denom_o, 0.0))
            mg1 = min(mg_pre, max((2930.0 * rho_g * (ph_i + p_exp) * vg1) / max(td_k * zd_exp, 1e-6), 0.0))

            # If free_gas_only cannot expel oil and oil alone sustains > p_exp, recompute true achievable pressure
            if phase_strategy == "free_gas_only" and vo1 > v_avail + 1e-12:
                k_space = 0.0 if expulsion_case == "compact_closure" else (mo_i + mg_i) / max(rho_k, 1e-6)
                actual_dp = _solve_guo_gas_quadratic(
                    mo_ret_g_cm3=mo1,
                    mg_free_g_cm3=0.0,
                    k_space_vol_cm3=k_space,
                    af=af_i,
                    mk_g_cm3=mk_i,
                    phi_nc=phi_i,
                    ph_mpa=ph_i,
                    temp_k=td_k,
                    rho_k_g_cm3=rho_k,
                    rho_o_g_cm3=rho_o,
                    rho_g_g_cm3=rho_g,
                    cw_per_mpa=p.water_compressibility,
                    ck_per_mpa=p.kerogen_compressibility,
                    co_per_mpa=p.oil_compressibility,
                    tc_k=p.gas_critical_temp_k,
                )

        exp_oil = max(mo_pre - mo1, 0.0)
        exp_gas = max(mg_pre - mg1, 0.0)
        self.mo_res[i] = mo1
        self.mg_res[i] = mg1
        self.has_expelled[i] = True
        self.expulsion_count[i] += 1
        self.tr_exp[i] = tr_i
        self.mo_gen_exp[i] = mo_i
        self.mg_gen_exp[i] = mg_i
        self.last_expulsion_case[i] = expulsion_case
        return actual_dp, exp_oil, exp_gas

    def finalize_diagnostics(self, retained_formations: list[str]) -> list[dict[str, Any]]:
        """Return ordered per-event diagnostic records (including any unmatched/unreached points)."""
        fm_set = set(retained_formations)
        records: list[dict[str, Any]] = []
        for ev_idx, pt in enumerate(self.paleo_points):
            if ev_idx in self.event_diagnostics:
                records.append(dict(self.event_diagnostics[ev_idx]))
                continue
            status = "formation_missing" if pt.formation not in fm_set else "not_evaluated"
            msg = (
                f"未找到目标层位「{pt.formation}」"
                if status == "formation_missing"
                else f"在 {pt.age_ma:g} Ma 时刻层位「{pt.formation}」尚未沉积或非烃源岩"
            )
            records.append({
                "event_index": ev_idx,
                "formation": pt.formation,
                "depth_m": pt.depth_m,
                "age_ma": pt.age_ma,
                "end_age_ma": pt.end_age_ma,
                "value": pt.value,
                "value_kind": pt.value_kind,
                "role": pt.role,
                "phase_strategy": pt.phase_strategy,
                "porosity_mode": pt.porosity_mode,
                "note": pt.note,
                "triggered": False,
                "trigger_count": 0,
                "status": status,
                "hydrostatic_mpa": None,
                "target_pp_mpa": None,
                "target_dp_mpa": None,
                "pre_pp_mpa": None,
                "pre_dp_mpa": None,
                "post_pp_mpa": None,
                "post_dp_mpa": None,
                "residual_mpa": None,
                "expelled_oil_mg_g_toc": 0.0,
                "expelled_gas_mg_g_toc": 0.0,
                "message": msg,
            })
        return records

    def step(
        self,
        *,
        z_mid_m: np.ndarray,
        phi_nc: np.ndarray,
        rho_matrix_kg_m3: np.ndarray,
        p_hydro_mpa: np.ndarray,
        temp_c: np.ndarray,
        ro: np.ndarray,
        toc_wt_pct: np.ndarray,
        hi_mg_g: np.ndarray,
        tr: np.ndarray,
        oil_gen_mg_g_toc: np.ndarray,
        gas_gen_mg_g_toc: np.ndarray,
        sec_gas_mg_g_toc: np.ndarray,
        kinetic_name: str,
        oil_fraction: float,
        t_prev_ma: float | None = None,
        t_curr_ma: float | None = None,
        fm_id_arr: np.ndarray | None = None,
        fm_names_by_id: Mapping[int, str] | None = None,
        mid_cell_by_fm: Mapping[str, int] | None = None,
        event_diag_cell: Mapping[int, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate Prof. Guo HC overpressure for all cells at the current geological time step."""
        n = len(z_mid_m)
        dp_out = np.zeros(n, dtype=float)
        pp_out = p_hydro_mpa.copy()
        pc_out = np.ones(n, dtype=float)

        p = self.params
        if not p.enabled or n == 0:
            return {
                "dp_mpa": dp_out,
                "pp_mpa": pp_out,
                "pc": pc_out,
                "expulsion_count": self.expulsion_count.copy(),
            }

        if p.porosity_source == "reciprocal":
            phi_use = np.asarray(
                reciprocal_compaction_porosity(z_mid_m, phi0=p.reciprocal_phi0, k_per_km=p.reciprocal_k_per_km),
                dtype=float,
            )
        else:
            phi_use = np.clip(np.asarray(phi_nc, dtype=float), 0.005, 0.90)

        rho_k = resolve_kerogen_density_g_cm3(kinetic_name, oil_fraction, p)
        rho_o = p.oil_density * 1e-3
        rho_w = p.water_density * 1e-3
        rho_g = p.gas_density_std * 1e-3

        # Pre-index paleo points that overlap the current time step [t_prev_ma, t_curr_ma]
        active_by_fm: dict[str, list[tuple[int, PaleoPressurePoint]]] = {}
        if self.paleo_points and t_prev_ma is not None and t_curr_ma is not None:
            for ev_idx, pt in enumerate(self.paleo_points):
                if pt.is_window():
                    t_end = float(pt.end_age_ma)
                    overlaps = (t_prev_ma >= t_end - 1e-9) and (t_curr_ma <= pt.age_ma + 1e-9)
                else:
                    overlaps = (t_prev_ma >= pt.age_ma - 1e-9) and (pt.age_ma >= t_curr_ma - 1e-9)
                if overlaps and pt.formation:
                    active_by_fm.setdefault(pt.formation, []).append((ev_idx, pt))

        for i in range(n):
            z_i = float(z_mid_m[i])
            prev_z_i = float(self.prev_z_mid_m[i]) if i < len(self.prev_z_mid_m) else float("nan")
            is_uplifting = np.isfinite(prev_z_i) and (z_i < prev_z_i - 0.5)
            self.prev_z_mid_m[i] = z_i

            ph_i = max(float(p_hydro_mpa[i]), 0.1)
            fm_name_i = ""
            if fm_id_arr is not None and fm_names_by_id is not None:
                fm_name_i = fm_names_by_id.get(int(fm_id_arr[i]), "")

            def _is_diag_cell(ev_idx_q: int) -> bool:
                if event_diag_cell is not None and ev_idx_q in event_diag_cell:
                    return event_diag_cell[ev_idx_q] == i
                return (mid_cell_by_fm is not None) and (mid_cell_by_fm.get(fm_name_i) == i)

            toc_i = float(toc_wt_pct[i])
            hi_i = float(hi_mg_g[i])
            tr_i = float(tr[i])
            if toc_i <= 0.0 or hi_i <= 0.0 or tr_i <= 1e-9:
                # Still record calibration / diagnostic points if the user put a point on a non-source or immature layer
                if fm_name_i in active_by_fm:
                    for ev_idx, pt in active_by_fm[fm_name_i]:
                        if _is_diag_cell(ev_idx) and ev_idx not in self.event_diagnostics:
                            t_dp = pt.target_overpressure_mpa(ph_i)
                            t_pp = ph_i + t_dp
                            self.event_diagnostics[ev_idx] = {
                                "event_index": ev_idx,
                                "formation": pt.formation,
                                "depth_m": pt.depth_m,
                                "age_ma": pt.age_ma,
                                "end_age_ma": pt.end_age_ma,
                                "value": pt.value,
                                "value_kind": pt.value_kind,
                                "role": pt.role,
                                "phase_strategy": pt.phase_strategy,
                                "porosity_mode": pt.porosity_mode,
                                "note": pt.note,
                                "triggered": False,
                                "trigger_count": 0,
                                "status": "calibration" if pt.role == "calibration" else "not_reached",
                                "hydrostatic_mpa": round(ph_i, 3),
                                "target_pp_mpa": round(t_pp, 3),
                                "target_dp_mpa": round(t_dp, 3),
                                "pre_pp_mpa": round(ph_i, 3),
                                "pre_dp_mpa": 0.0,
                                "post_pp_mpa": round(ph_i, 3),
                                "post_dp_mpa": 0.0,
                                "residual_mpa": round(ph_i - t_pp, 3),
                                "expelled_oil_mg_g_toc": 0.0,
                                "expelled_gas_mg_g_toc": 0.0,
                                "message": (
                                    f"标定参考点：计算 {ph_i:.2f} MPa vs 实测 {t_pp:.2f} MPa"
                                    if pt.role == "calibration"
                                    else f"未触发泄压：{pt.formation} 在 {pt.age_ma:g} Ma 时尚未生烃（静水压 {ph_i:.2f} MPa）"
                                ),
                            }
                continue

            phi_i = float(phi_use[i])
            temp_i = float(temp_c[i])
            ro_i = float(ro[i])
            # Dry solid matrix mass per cm^3 of bulk rock (g/cm^3); TOC is dry-rock wt%
            rho_solid_g_cm3 = (1.0 - phi_i) * float(rho_matrix_kg_m3[i]) * 1e-3
            mk_i = rho_solid_g_cm3 * (toc_i * 1e-2) * p.om_toc_factor

            # Cumulative generated fluid oil & gas masses per cm^3 of rock (g/cm^3)
            mo_i = max(float(oil_gen_mg_g_toc[i]) * 1e-3 * mk_i, 0.0)
            mg_i = max(float(gas_gen_mg_g_toc[i]) * 1e-3 * mk_i, 0.0)
            sec_gas_i = float(sec_gas_mg_g_toc[i])
            total_hc_i = max(float(oil_gen_mg_g_toc[i]) + float(gas_gen_mg_g_toc[i]), 0.0)

            kind = select_guo_model_kind(
                kinetic_name, oil_fraction, ro_i, sec_gas_i, p, total_hc_mg_g_toc=total_hc_i
            )
            self.used_model_kinds.add(kind)
            af_i = float(np.clip((hi_i * 1e-3) * tr_i, 0.0, 1.0))
            active_exp_case = self.last_expulsion_case[i]

            if kind == "oil":
                if not self.has_expelled[i]:
                    dp_i = guo_oil_overpressure_pre_expulsion(
                        hi_mg_g=hi_i,
                        tr=tr_i,
                        mk_g_cm3=mk_i,
                        phi_nc=phi_i,
                        ph_mpa=ph_i,
                        alpha=p.oil_retention_alpha,
                        rho_k_g_cm3=rho_k,
                        rho_o_g_cm3=rho_o,
                        cw_per_mpa=p.water_compressibility,
                        ck_per_mpa=p.kerogen_compressibility,
                        co_per_mpa=p.oil_compressibility,
                        use_ph_compression=p.use_oil_hydrostatic_compression,
                    )
                else:
                    dp_i = guo_oil_overpressure_post_expulsion(
                        hi_mg_g=hi_i,
                        tr=tr_i,
                        tr_exp=float(self.tr_exp[i]),
                        mo_res_g_cm3=float(self.mo_res[i]),
                        mk_g_cm3=mk_i,
                        phi_nc=phi_i,
                        ph_mpa=ph_i,
                        expulsion_case=active_exp_case,
                        alpha=p.oil_retention_alpha,
                        rho_k_g_cm3=rho_k,
                        rho_o_g_cm3=rho_o,
                        cw_per_mpa=p.water_compressibility,
                        ck_per_mpa=p.kerogen_compressibility,
                        co_per_mpa=p.oil_compressibility,
                        use_ph_compression=p.use_oil_hydrostatic_compression,
                    )
            else:
                if not self.has_expelled[i]:
                    dp_i = guo_gas_overpressure_pre_expulsion(
                        hi_mg_g=hi_i,
                        tr=tr_i,
                        mo_gen_g_cm3=mo_i,
                        mg_gen_g_cm3=mg_i,
                        mk_g_cm3=mk_i,
                        phi_nc=phi_i,
                        ph_mpa=ph_i,
                        temp_c=temp_i,
                        alpha=p.oil_retention_alpha,
                        beta=p.gas_retention_beta,
                        rho_k_g_cm3=rho_k,
                        rho_o_g_cm3=rho_o,
                        rho_w_g_cm3=rho_w,
                        rho_g_g_cm3=rho_g,
                        cw_per_mpa=p.water_compressibility,
                        ck_per_mpa=p.kerogen_compressibility,
                        co_per_mpa=p.oil_compressibility,
                        sgo_g_g=p.gas_solubility_oil,
                        sgw_g_g=p.gas_solubility_water,
                        tc_k=p.gas_critical_temp_k,
                    )
                else:
                    dp_i = guo_gas_overpressure_post_expulsion(
                        hi_mg_g=hi_i,
                        tr=tr_i,
                        mo_gen_g_cm3=mo_i,
                        mg_gen_g_cm3=mg_i,
                        mo_gen_exp_g_cm3=float(self.mo_gen_exp[i]),
                        mg_gen_exp_g_cm3=float(self.mg_gen_exp[i]),
                        mo_res_g_cm3=float(self.mo_res[i]),
                        mg_res_g_cm3=float(self.mg_res[i]),
                        mk_g_cm3=mk_i,
                        phi_nc=phi_i,
                        ph_mpa=ph_i,
                        temp_c=temp_i,
                        expulsion_case=active_exp_case,
                        alpha=p.oil_retention_alpha,
                        beta=p.gas_retention_beta,
                        rho_k_g_cm3=rho_k,
                        rho_o_g_cm3=rho_o,
                        rho_g_g_cm3=rho_g,
                        cw_per_mpa=p.water_compressibility,
                        ck_per_mpa=p.kerogen_compressibility,
                        co_per_mpa=p.oil_compressibility,
                        tc_k=p.gas_critical_temp_k,
                    )

            # 1) Check user-specified paleo-pressure calibration & tectonic expulsion events for this formation
            uid_i = int(self.cell_uids[i])
            if fm_name_i and fm_name_i in active_by_fm:
                for ev_idx, pt in active_by_fm[fm_name_i]:
                    t_dp = pt.target_overpressure_mpa(ph_i)
                    t_pp = ph_i + t_dp
                    pre_dp = max(dp_i, 0.0)
                    pre_pp = ph_i + pre_dp

                    if pt.role == "calibration":
                        if _is_diag_cell(ev_idx) and ev_idx not in self.event_diagnostics:
                            res_mpa = pre_pp - t_pp
                            self.event_diagnostics[ev_idx] = {
                                "event_index": ev_idx,
                                "formation": pt.formation,
                                "depth_m": pt.depth_m,
                                "age_ma": pt.age_ma,
                                "end_age_ma": pt.end_age_ma,
                                "value": pt.value,
                                "value_kind": pt.value_kind,
                                "role": pt.role,
                                "phase_strategy": pt.phase_strategy,
                                "porosity_mode": pt.porosity_mode,
                                "note": pt.note,
                                "triggered": False,
                                "trigger_count": 0,
                                "status": "calibration",
                                "hydrostatic_mpa": round(ph_i, 3),
                                "target_pp_mpa": round(t_pp, 3),
                                "target_dp_mpa": round(t_dp, 3),
                                "pre_pp_mpa": round(pre_pp, 3),
                                "pre_dp_mpa": round(pre_dp, 3),
                                "post_pp_mpa": round(pre_pp, 3),
                                "post_dp_mpa": round(pre_dp, 3),
                                "residual_mpa": round(res_mpa, 3),
                                "expelled_oil_mg_g_toc": 0.0,
                                "expelled_gas_mg_g_toc": 0.0,
                                "message": f"标定参考点：计算 {pre_pp:.2f} MPa vs 实测 {t_pp:.2f} MPa（偏差 {res_mpa:+.2f} MPa）",
                            }
                        continue

                    # Tectonic expulsion event: only active when apply_tectonic_constraints is True
                    if not self.apply_tectonic_constraints:
                        continue
                    is_win = pt.is_window()
                    if not is_win and (ev_idx, uid_i) in self._consumed_events:
                        continue
                    if not is_win:
                        self._consumed_events.add((ev_idx, uid_i))

                    # Resolve effective porosity case with uplift protection
                    if pt.porosity_mode == "auto":
                        if is_uplifting:
                            tec_case = "keep_porosity"
                        else:
                            tec_case = "compact_closure" if p.expulsion_mode == "compact_closure" else "keep_porosity"
                    else:
                        tec_case = "keep_porosity" if (is_uplifting and pt.porosity_mode == "compact_closure") else pt.porosity_mode

                    # Strict unilateral release: only expel when P_calc > P_target
                    if pre_dp > t_dp + 1e-6:
                        post_dp, exp_oil_g, exp_gas_g = self._apply_expulsion_reset(
                            i=i,
                            kind=kind,
                            p_x=pre_dp,
                            p_exp=t_dp,
                            expulsion_case=tec_case,
                            phase_strategy=pt.phase_strategy,
                            hi_i=hi_i,
                            tr_i=tr_i,
                            af_i=af_i,
                            mk_i=mk_i,
                            phi_i=phi_i,
                            ph_i=ph_i,
                            temp_i=temp_i,
                            ro_i=ro_i,
                            mo_i=mo_i,
                            mg_i=mg_i,
                            rho_k=rho_k,
                            rho_o=rho_o,
                            rho_w=rho_w,
                            rho_g=rho_g,
                            is_tectonic=True,
                        )
                        dp_i = post_dp
                        if _is_diag_cell(ev_idx):
                            mg_toc_scale = 1000.0 / max(mk_i, 1e-12)
                            exp_oil_mgtoc = exp_oil_g * mg_toc_scale
                            exp_gas_mgtoc = exp_gas_g * mg_toc_scale
                            prev_rec = self.event_diagnostics.get(ev_idx)
                            if prev_rec is None:
                                uplift_note = "（抬升期自动按情形A保护）" if is_uplifting else ""
                                self.event_diagnostics[ev_idx] = {
                                    "event_index": ev_idx,
                                    "formation": pt.formation,
                                    "depth_m": pt.depth_m,
                                    "age_ma": pt.age_ma,
                                    "end_age_ma": pt.end_age_ma,
                                    "value": pt.value,
                                    "value_kind": pt.value_kind,
                                    "role": pt.role,
                                    "phase_strategy": pt.phase_strategy,
                                    "porosity_mode": tec_case,
                                    "note": pt.note,
                                    "triggered": True,
                                    "trigger_count": 1,
                                    "status": "triggered",
                                    "hydrostatic_mpa": round(ph_i, 3),
                                    "target_pp_mpa": round(t_pp, 3),
                                    "target_dp_mpa": round(t_dp, 3),
                                    "pre_pp_mpa": round(pre_pp, 3),
                                    "pre_dp_mpa": round(pre_dp, 3),
                                    "post_pp_mpa": round(ph_i + post_dp, 3),
                                    "post_dp_mpa": round(post_dp, 3),
                                    "residual_mpa": round(pre_pp - t_pp, 3),
                                    "expelled_oil_mg_g_toc": round(exp_oil_mgtoc, 3),
                                    "expelled_gas_mg_g_toc": round(exp_gas_mgtoc, 3),
                                    "message": (
                                        f"已触发构造泄压{uplift_note}：{pre_pp:.2f} → {ph_i + post_dp:.2f} MPa，"
                                        f"排油 {exp_oil_mgtoc:.2f} / 排气 {exp_gas_mgtoc:.2f} mg/g TOC"
                                    ),
                                }
                            else:
                                prev_rec["trigger_count"] += 1
                                prev_rec["post_pp_mpa"] = round(ph_i + post_dp, 3)
                                prev_rec["post_dp_mpa"] = round(post_dp, 3)
                                prev_rec["expelled_oil_mg_g_toc"] = round(
                                    float(prev_rec["expelled_oil_mg_g_toc"]) + exp_oil_mgtoc, 3
                                )
                                prev_rec["expelled_gas_mg_g_toc"] = round(
                                    float(prev_rec["expelled_gas_mg_g_toc"]) + exp_gas_mgtoc, 3
                                )
                                prev_rec["message"] = (
                                    f"窗口期持续构造泄压（{prev_rec['trigger_count']} 步）："
                                    f"累计排油 {prev_rec['expelled_oil_mg_g_toc']:.2f} / 排气 {prev_rec['expelled_gas_mg_g_toc']:.2f} mg/g TOC"
                                )
                    elif _is_diag_cell(ev_idx) and ev_idx not in self.event_diagnostics:
                        diff_mpa = pre_pp - t_pp
                        self.event_diagnostics[ev_idx] = {
                            "event_index": ev_idx,
                            "formation": pt.formation,
                            "depth_m": pt.depth_m,
                            "age_ma": pt.age_ma,
                            "end_age_ma": pt.end_age_ma,
                            "value": pt.value,
                            "value_kind": pt.value_kind,
                            "role": pt.role,
                            "phase_strategy": pt.phase_strategy,
                            "porosity_mode": tec_case,
                            "note": pt.note,
                            "triggered": False,
                            "trigger_count": 0,
                            "status": "not_reached",
                            "hydrostatic_mpa": round(ph_i, 3),
                            "target_pp_mpa": round(t_pp, 3),
                            "target_dp_mpa": round(t_dp, 3),
                            "pre_pp_mpa": round(pre_pp, 3),
                            "pre_dp_mpa": round(pre_dp, 3),
                            "post_pp_mpa": round(pre_pp, 3),
                            "post_dp_mpa": round(pre_dp, 3),
                            "residual_mpa": round(diff_mpa, 3),
                            "expelled_oil_mg_g_toc": 0.0,
                            "expelled_gas_mg_g_toc": 0.0,
                            "message": (
                                f"未触发泄压：计算压力 {pre_pp:.2f} MPa ≤ 实测 {t_pp:.2f} MPa"
                                f"（差值 {diff_mpa:+.2f} MPa，已拒绝强行抬高压力）"
                            ),
                        }

            # 2) Check episodic hydraulic fracturing expulsion trigger
            if p.expulsion_mode != "none" and ph_i > 0.5:
                dp_frac = max((p.fracture_pressure_coeff - 1.0) * ph_i, 0.1)
                if dp_i >= dp_frac:
                    if p.reclosing_mode == "pressure_coeff":
                        raw_p_exp = max((p.reclosing_pressure_coeff - 1.0) * ph_i, 0.0)
                    else:
                        raw_p_exp = max(p.post_expulsion_dp_mpa, 0.0)
                    p_exp = min(raw_p_exp, 0.95 * dp_frac)
                    self.auto_fracture_expulsion_hits += 1
                    dp_i, _, _ = self._apply_expulsion_reset(
                        i=i,
                        kind=kind,
                        p_x=dp_frac,
                        p_exp=p_exp,
                        expulsion_case=p.expulsion_mode,
                        phase_strategy="gas_first",
                        hi_i=hi_i,
                        tr_i=tr_i,
                        af_i=af_i,
                        mk_i=mk_i,
                        phi_i=phi_i,
                        ph_i=ph_i,
                        temp_i=temp_i,
                        ro_i=ro_i,
                        mo_i=mo_i,
                        mg_i=mg_i,
                        rho_k=rho_k,
                        rho_o=rho_o,
                        rho_w=rho_w,
                        rho_g=rho_g,
                        is_tectonic=False,
                    )

            dp_out[i] = max(dp_i, 0.0)
            pp_out[i] = ph_i + dp_out[i]
            pc_out[i] = pp_out[i] / ph_i if ph_i > 0.01 else 1.0

        return {
            "dp_mpa": dp_out,
            "pp_mpa": pp_out,
            "pc": pc_out,
            "expulsion_count": self.expulsion_count.copy(),
        }
