"""BasinMod-aligned lithology library, thermal conductivity corrections, and fluid properties."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping
import numpy as np

G = 9.80665  # m/s^2
RHO_WATER_REF = 1030.0  # kg/m^3, formation brine reference density
WATER_COMPRESSIBILITY = 4.5e-10  # Pa^-1
CP_WATER = 4184.0  # J / (kg * K)

SEKIGUCHI_T0_K = 293.15
SEKIGUCHI_TM_K = 1473.0
SEKIGUCHI_KM = 1.8418

LITHOLOGY_ORDER: tuple[str, ...] = (
    "Sandstone",
    "Siltstone",
    "Shale",
    "Limestone",
    "Dolomite",
    "Evaporite",
    "Kerogen",
    "Igneous",
)

LITHOLOGY_CN_NAMES: dict[str, str] = {
    "Sandstone": "砂岩",
    "Siltstone": "粉砂岩",
    "Shale": "泥页岩",
    "Limestone": "灰岩",
    "Dolomite": "白云岩",
    "Evaporite": "蒸发岩",
    "Kerogen": "干酪根",
    "Igneous": "火成岩",
}

LITHOLOGY_COLORS: dict[str, str] = {
    "Sandstone": "#F2CF59",
    "Siltstone": "#D99B52",
    "Shale": "#6C7D8C",
    "Limestone": "#5AA9E6",
    "Dolomite": "#7F6CC4",
    "Evaporite": "#EF8A8B",
    "Kerogen": "#4A3D33",
    "Igneous": "#C85A43",
}


@dataclass(frozen=True)
class FluidRockConstants:
    """Editable physical constants governing fluid properties, thermal correction, and fracturing."""

    gravity: float = G
    rho_water_ref: float = RHO_WATER_REF
    water_compressibility: float = WATER_COMPRESSIBILITY
    cp_water: float = CP_WATER
    sekiguchi_t0_k: float = SEKIGUCHI_T0_K
    sekiguchi_tm_k: float = SEKIGUCHI_TM_K
    sekiguchi_km: float = SEKIGUCHI_KM
    water_k_const: float = 0.60
    unload_compaction_ratio: float = 0.05
    fracture_perm_multiplier: float = 50.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FluidRockConstants":
        if not isinstance(data, Mapping):
            return cls()
        defaults = asdict(cls())
        merged = {k: float(data[k]) if k in data and data[k] is not None else v for k, v in defaults.items()}
        return cls(**merged)


@dataclass(frozen=True)
class LithologyProps:
    """Physical, thermal, compaction, and hydraulic properties of a pure or mixed lithology."""

    name: str
    phi0: float                 # Initial surface porosity (fraction)
    compaction_k: float         # Athy depth compaction factor (1/km)
    rho_matrix: float           # Solid matrix density (kg/m^3)
    k_matrix_20: float          # Matrix thermal conductivity at 20 C (W/(m*K))
    heat_capacity: float        # Specific heat capacity of solid matrix (J/(kg*K))
    radiogenic_heat: float      # Radiogenic heat production of solid matrix (W/m^3)
    log10_k_ref: float          # log10(permeability in m^2) at phi_ref
    phi_ref: float              # Reference porosity for permeability law
    perm_slope: float           # d(log10 k) / d(phi)
    k_min: float = 1e-22        # Minimum permeability floor (m^2)
    k_max: float = 1e-11        # Maximum permeability ceiling (m^2)

    @property
    def beta_stress(self) -> float:
        """Effective-stress compressibility (Pa^-1) consistent with Athy k under hydrostatic bulk loading."""
        return self.beta_stress_for(RHO_WATER_REF, G)

    def beta_stress_for(self, rho_water: float = RHO_WATER_REF, gravity: float = G) -> float:
        avg_solid_frac = max(1.0 - 0.5 * self.phi0, 0.55)
        buoyant_grad = max(avg_solid_frac * (self.rho_matrix - rho_water) * gravity, 4000.0)
        k_per_m = self.compaction_k / 1000.0
        return k_per_m / buoyant_grad

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "LithologyProps":
        base = BASINMOD_LITHOLOGIES.get(name)
        def getf(key: str, fallback: float) -> float:
            val = data.get(key)
            return float(val) if val is not None and val != "" else fallback

        return cls(
            name=name,
            phi0=getf("phi0", base.phi0 if base else 0.45),
            compaction_k=getf("compaction_k", base.compaction_k if base else 0.40),
            rho_matrix=getf("rho_matrix", base.rho_matrix if base else 2650.0),
            k_matrix_20=getf("k_matrix_20", base.k_matrix_20 if base else 2.5),
            heat_capacity=getf("heat_capacity", base.heat_capacity if base else 860.0),
            radiogenic_heat=getf("radiogenic_heat", base.radiogenic_heat if base else 1.0e-6),
            log10_k_ref=getf("log10_k_ref", base.log10_k_ref if base else -18.0),
            phi_ref=getf("phi_ref", base.phi_ref if base else 0.15),
            perm_slope=getf("perm_slope", base.perm_slope if base else 8.0),
            k_min=getf("k_min", base.k_min if base else 1e-22),
            k_max=getf("k_max", base.k_max if base else 1e-11),
        )


# Standard BasinMod 1D end-member matrix properties (aligned with BasinMod 1D defaults:
# phi0, exponential compaction k, matrix density, 20 C thermal conductivity, and volumetric heat capacity / rho_m)
BASINMOD_LITHOLOGIES: dict[str, LithologyProps] = {
    "Sandstone": LithologyProps(
        name="Sandstone",
        phi0=0.45,
        compaction_k=0.27,
        rho_matrix=2640.0,
        k_matrix_20=4.4,
        heat_capacity=1061.0,   # 2800 kJ/(m^3*C) / 2640 kg/m^3
        radiogenic_heat=0.8e-6,
        log10_k_ref=-13.5,
        phi_ref=0.25,
        perm_slope=8.0,
        k_min=1e-19,
        k_max=1e-12,
    ),
    "Siltstone": LithologyProps(
        name="Siltstone",
        phi0=0.55,
        compaction_k=0.41,
        rho_matrix=2640.0,
        k_matrix_20=2.0,
        heat_capacity=1004.0,   # 2650 kJ/(m^3*C) / 2640 kg/m^3
        radiogenic_heat=1.3e-6,
        log10_k_ref=-17.5,
        phi_ref=0.20,
        perm_slope=7.5,
        k_min=1e-21,
        k_max=1e-15,
    ),
    "Shale": LithologyProps(
        name="Shale",
        phi0=0.60,
        compaction_k=0.51,
        rho_matrix=2600.0,
        k_matrix_20=1.5,
        heat_capacity=808.0,    # 2100 kJ/(m^3*C) / 2600 kg/m^3
        radiogenic_heat=2.0e-6,
        log10_k_ref=-20.3,
        phi_ref=0.15,
        perm_slope=7.0,
        k_min=1e-22,
        k_max=1e-17,
    ),
    "Limestone": LithologyProps(
        name="Limestone",
        phi0=0.60,
        compaction_k=0.22,
        rho_matrix=2720.0,
        k_matrix_20=2.9,
        heat_capacity=956.0,    # 2600 kJ/(m^3*C) / 2720 kg/m^3
        radiogenic_heat=0.5e-6,
        log10_k_ref=-18.5,
        phi_ref=0.15,
        perm_slope=8.0,
        k_min=1e-22,
        k_max=1e-15,
    ),
    "Dolomite": LithologyProps(
        name="Dolomite",
        phi0=0.60,
        compaction_k=0.22,
        rho_matrix=2850.0,
        k_matrix_20=4.8,
        heat_capacity=912.0,    # 2600 kJ/(m^3*C) / 2850 kg/m^3
        radiogenic_heat=0.4e-6,
        log10_k_ref=-18.0,
        phi_ref=0.15,
        perm_slope=8.0,
        k_min=1e-22,
        k_max=1e-15,
    ),
    "Evaporite": LithologyProps(
        name="Evaporite",
        phi0=0.0,
        compaction_k=0.0,
        rho_matrix=2150.0,
        k_matrix_20=5.4,
        heat_capacity=814.0,    # 1750 kJ/(m^3*C) / 2150 kg/m^3
        radiogenic_heat=0.1e-6,
        log10_k_ref=-21.5,
        phi_ref=0.02,
        perm_slope=8.0,
        k_min=1e-22,
        k_max=1e-19,
    ),
    "Kerogen": LithologyProps(
        name="Kerogen",
        phi0=0.40,
        compaction_k=0.50,
        rho_matrix=1250.0,
        k_matrix_20=0.3,
        heat_capacity=1200.0,
        radiogenic_heat=0.5e-6,
        log10_k_ref=-20.0,
        phi_ref=0.10,
        perm_slope=10.0,
        k_min=1e-22,
        k_max=1e-17,
    ),
    "Igneous": LithologyProps(
        name="Igneous",
        phi0=0.0,
        compaction_k=0.0,
        rho_matrix=2650.0,
        k_matrix_20=2.9,
        heat_capacity=943.0,    # 2500 kJ/(m^3*C) / 2650 kg/m^3
        radiogenic_heat=2.5e-6,
        log10_k_ref=-20.0,
        phi_ref=0.02,
        perm_slope=8.0,
        k_min=1e-22,
        k_max=1e-17,
    ),
}


def build_lithology_library(overrides: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, LithologyProps]:
    """Merge user-customized lithology parameters onto standard BasinMod 8 end-members."""
    lib = dict(BASINMOD_LITHOLOGIES)
    if isinstance(overrides, Mapping):
        for name in LITHOLOGY_ORDER:
            if name in overrides and isinstance(overrides[name], Mapping):
                lib[name] = LithologyProps.from_dict(name, overrides[name])
    return lib


def lithology_library_to_dict(library: Mapping[str, LithologyProps] = BASINMOD_LITHOLOGIES) -> dict[str, dict[str, Any]]:
    return {name: library[name].to_dict() for name in LITHOLOGY_ORDER if name in library}


def mix_lithologies(
    name: str,
    fractions: Mapping[str, float],
    library: Mapping[str, LithologyProps] = BASINMOD_LITHOLOGIES,
    thermal_mixing: str = "geometric",
) -> LithologyProps:
    """Create a mixed lithology from percentage or fractional end-member composition."""
    items = [(k, float(v)) for k, v in fractions.items() if float(v) > 0.0]
    if not items:
        raise ValueError(f"Lithology '{name}' has no positive fractions.")
    total = sum(v for _, v in items)
    weights = [(library[k], v / total) for k, v in items]

    phi0 = sum(p.phi0 * w for p, w in weights)
    compaction_k = sum(p.compaction_k * w for p, w in weights)
    rho_matrix = sum(p.rho_matrix * w for p, w in weights)
    heat_capacity = sum(p.heat_capacity * w for p, w in weights)
    radiogenic_heat = sum(p.radiogenic_heat * w for p, w in weights)

    if thermal_mixing == "harmonic":
        k_matrix_20 = 1.0 / sum(w / p.k_matrix_20 for p, w in weights)
    elif thermal_mixing == "geometric":
        k_matrix_20 = float(np.exp(sum(w * np.log(p.k_matrix_20) for p, w in weights)))
    elif thermal_mixing == "arithmetic":
        k_matrix_20 = sum(p.k_matrix_20 * w for p, w in weights)
    else:
        raise ValueError(f"Unknown thermal_mixing mode: {thermal_mixing}")

    phi_ref = sum(p.phi_ref * w for p, w in weights)
    perm_slope = sum(p.perm_slope * w for p, w in weights)
    k_at_phi_ref = [10.0 ** (p.log10_k_ref + p.perm_slope * (phi_ref - p.phi_ref)) for p, _ in weights]
    k_vert_harmonic = 1.0 / sum(w / max(kv, 1e-24) for kv, (_, w) in zip(k_at_phi_ref, weights))
    log10_k_ref = float(np.log10(max(k_vert_harmonic, 1e-24)))
    k_min = min(p.k_min for p, _ in weights)
    k_max = max(p.k_max for p, _ in weights)

    return LithologyProps(
        name=name,
        phi0=phi0,
        compaction_k=compaction_k,
        rho_matrix=rho_matrix,
        k_matrix_20=k_matrix_20,
        heat_capacity=heat_capacity,
        radiogenic_heat=radiogenic_heat,
        log10_k_ref=log10_k_ref,
        phi_ref=phi_ref,
        perm_slope=perm_slope,
        k_min=k_min,
        k_max=k_max,
    )


def sekiguchi_matrix_conductivity(
    k_20: np.ndarray | float,
    temp_c: np.ndarray | float,
    *,
    t0_k: float = SEKIGUCHI_T0_K,
    tm_k: float = SEKIGUCHI_TM_K,
    k_m: float = SEKIGUCHI_KM,
) -> np.ndarray:
    """Sekiguchi (1984) temperature correction for rock matrix thermal conductivity."""
    t_k = np.maximum(np.asarray(temp_c, dtype=float) + 273.15, 250.0)
    k0 = np.asarray(k_20, dtype=float)
    factor = (1.0 / t_k - 1.0 / tm_k) / (1.0 / t0_k - 1.0 / tm_k)
    k_t = k_m + (k0 - k_m) * factor
    return np.maximum(k_t, 0.25)


def water_thermal_conductivity(temp_c: np.ndarray | float) -> np.ndarray:
    """Deming & Chapman (1988) temperature-dependent pore water thermal conductivity (W/(m*K))."""
    tc = np.clip(np.asarray(temp_c, dtype=float), 0.0, 300.0)
    return 0.5648 + 1.878e-3 * tc - 7.231e-6 * (tc ** 2)


def bulk_thermal_conductivity(
    k_matrix_20: np.ndarray,
    phi: np.ndarray,
    temp_c: np.ndarray,
    apply_temp_correction: bool = True,
    *,
    apply_water_temp_correction: bool | None = None,
    constants: FluidRockConstants | None = None,
) -> np.ndarray:
    """Geometric mean bulk thermal conductivity of matrix + pore water."""
    c = constants or FluidRockConstants()
    use_water_corr = apply_temp_correction if apply_water_temp_correction is None else bool(apply_water_temp_correction)
    k_m = (
        sekiguchi_matrix_conductivity(k_matrix_20, temp_c, t0_k=c.sekiguchi_t0_k, tm_k=c.sekiguchi_tm_k, k_m=c.sekiguchi_km)
        if apply_temp_correction
        else np.asarray(k_matrix_20, dtype=float)
    )
    k_w = water_thermal_conductivity(temp_c) if use_water_corr else np.full_like(k_m, c.water_k_const)
    phi_c = np.clip(phi, 0.0, 0.95)
    return (k_m ** (1.0 - phi_c)) * (k_w ** phi_c)


def water_viscosity(temp_c: np.ndarray | float, salinity_frac: float = 0.035) -> np.ndarray:
    """Batzle & Wang (1992) empirical brine dynamic viscosity (Pa*s)."""
    tc = np.clip(np.asarray(temp_c, dtype=float), 1.0, 300.0)
    s = float(salinity_frac)
    exponent = (0.42 * ((s ** 0.8) - 0.17) ** 2 + 0.045) * (tc ** 0.8)
    visc_cp = 0.1 + 0.333 * s + (1.65 + 91.9 * (s ** 3)) * np.exp(-exponent)
    return np.maximum(visc_cp * 1e-3, 5e-5)


def compute_permeability(
    phi: np.ndarray,
    log10_k_ref: np.ndarray,
    phi_ref: np.ndarray,
    perm_slope: np.ndarray,
    k_min: np.ndarray,
    k_max: np.ndarray,
) -> np.ndarray:
    """Porosity-dependent rock permeability (m^2) bounded by lithology limits."""
    log_k = log10_k_ref + perm_slope * (phi - phi_ref)
    k = 10.0 ** np.clip(log_k, -25.0, -9.0)
    return np.clip(k, k_min, k_max)
