"""Organic thermal maturity (Easy%Ro) and kerogen hydrocarbon generation/expulsion kinetics."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

R_KCAL = 1.98720425864083e-3  # kcal / (mol * K)
SEC_PER_MA = 365.25 * 24.0 * 3600.0 * 1e6  # seconds per million years


# Sweeney & Burnham (1990), AAPG Bulletin 74(10), Table 1: EASY%Ro
EASY_RO_E_KCAL = np.array(
    [34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72],
    dtype=float,
)
EASY_RO_WEIGHTS = np.array(
    [0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.04, 0.04, 0.07,
     0.06, 0.06, 0.06, 0.05, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01],
    dtype=float,
)
EASY_RO_A_SEC = 1.0e13  # s^-1


def _integrate_parallel_step(
    remaining: np.ndarray,
    t_start_c: np.ndarray,
    t_end_c: np.ndarray,
    dt_ma: float,
    e_kcal: np.ndarray,
    freq_a_sec: float,
    n_substeps: int = 8,
) -> np.ndarray:
    """Advance first-order parallel reaction extents over a linear temperature step.

    Uses midpoint quadrature over substeps for unconditional stability and high accuracy
    even for steep heating/cooling intervals.
    """
    if dt_ma <= 0.0:
        return remaining
    dt_sub_sec = (dt_ma * SEC_PER_MA) / n_substeps
    t0 = np.asarray(t_start_c, dtype=float)[:, None] + 273.15
    t1 = np.asarray(t_end_c, dtype=float)[:, None] + 273.15
    e_over_r = (e_kcal / R_KCAL)[None, :]

    integral_k = np.zeros_like(remaining, dtype=float)
    for s in range(n_substeps):
        frac = (s + 0.5) / n_substeps
        t_mid = np.maximum(t0 + frac * (t1 - t0), 250.0)
        # k(T) = A * exp(-E / (R*T))
        k_rate = freq_a_sec * np.exp(-e_over_r / t_mid)
        integral_k += k_rate * dt_sub_sec

    return remaining * np.exp(-np.minimum(integral_k, 700.0))


class EasyRoModel:
    """Sweeney & Burnham (1990) Easy%Ro kinetic vitrinite reflectance model."""

    def __init__(self, n_nodes: int):
        self.remaining = np.ones((n_nodes, len(EASY_RO_E_KCAL)), dtype=float)

    def resize_append(self, n_new: int) -> None:
        if n_new > 0:
            self.remaining = np.vstack([self.remaining, np.ones((n_new, len(EASY_RO_E_KCAL)), dtype=float)])

    def step(self, t_start_c: np.ndarray, t_end_c: np.ndarray, dt_ma: float) -> np.ndarray:
        self.remaining = _integrate_parallel_step(
            self.remaining, t_start_c, t_end_c, dt_ma, EASY_RO_E_KCAL, EASY_RO_A_SEC
        )
        return self.ro()

    def extent(self) -> np.ndarray:
        # F = sum(w_i * (1 - x_i))
        return np.dot(1.0 - self.remaining, EASY_RO_WEIGHTS)

    def ro(self) -> np.ndarray:
        f_val = np.clip(self.extent(), 0.0, 0.85)
        return np.exp(-1.6 + 3.7 * f_val)


@dataclass(frozen=True)
class KineticPreset:
    """Discrete parallel first-order activation energy distribution for kerogen cracking."""

    name: str
    e_kcal: np.ndarray
    weights: np.ndarray
    freq_a_sec: float
    default_hi: float        # mg HC / g TOC
    oil_fraction: float      # fraction of primary HC that is liquid oil (rest gas)
    rho_kerogen: float = 1250.0  # kg/m^3
    rho_hc: float = 750.0        # kg/m^3 effective generated HC density at reservoir P-T

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "e_kcal": [float(x) for x in self.e_kcal],
            "weights": [float(x) for x in self.weights],
            "freq_a_sec": float(self.freq_a_sec),
            "default_hi": float(self.default_hi),
            "oil_fraction": float(self.oil_fraction),
            "rho_kerogen": float(self.rho_kerogen),
            "rho_hc": float(self.rho_hc),
        }

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "KineticPreset":
        e_arr = np.asarray(data["e_kcal"], dtype=float)
        w_arr = np.asarray(data["weights"], dtype=float)
        if e_arr.ndim != 1 or w_arr.ndim != 1 or len(e_arr) == 0 or len(e_arr) != len(w_arr):
            raise ValueError(f"动力学模型 '{name}' 的活化能与权重长度不匹配。")
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError(f"动力学模型 '{name}' 的权重之和必须大于 0。")
        if abs(w_sum - 1.0) > 1e-12:
            w_arr = w_arr / w_sum
        return cls(
            name=name,
            e_kcal=e_arr,
            weights=w_arr,
            freq_a_sec=float(data["freq_a_sec"]),
            default_hi=float(data.get("default_hi", 550.0)),
            oil_fraction=float(data.get("oil_fraction", 0.80)),
            rho_kerogen=float(data.get("rho_kerogen", 1250.0)),
            rho_hc=float(data.get("rho_hc", 750.0)),
        )


# Burnham (1989) / LLNL standard marine Type II kerogen (BasinMod 'Type II (Burnham 89)')
BURNHAM_1989_TYPE_II = KineticPreset(
    name="Type II (Burnham '89)",
    e_kcal=np.array([49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0], dtype=float),
    weights=np.array([0.05, 0.20, 0.50, 0.15, 0.05, 0.02, 0.02, 0.01], dtype=float),
    freq_a_sec=3.0e13,
    default_hi=550.0,
    oil_fraction=0.80,
)

BURNHAM_1989_TYPE_I = KineticPreset(
    name="Type I (Burnham '89)",
    e_kcal=np.array([51.0, 52.0, 53.0, 54.0, 55.0], dtype=float),
    weights=np.array([0.07, 0.20, 0.56, 0.12, 0.05], dtype=float),
    freq_a_sec=5.0e13,
    default_hi=750.0,
    oil_fraction=0.90,
)

BURNHAM_1989_TYPE_III = KineticPreset(
    name="Type III (Burnham '89)",
    e_kcal=np.array([48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 64.0], dtype=float),
    weights=np.array([0.04, 0.10, 0.18, 0.24, 0.18, 0.12, 0.08, 0.04, 0.02], dtype=float),
    freq_a_sec=1.6e13,
    default_hi=200.0,
    oil_fraction=0.25,
)

# Classic BasinMod 1-D LLNL & Tissot et al. (1987) Organofacies/Kerogen Presets
BMOD_LLNL_TYPE_I = KineticPreset(
    name="Type I (BMOD-1D LLNL)",
    e_kcal=np.array([50.0, 51.0, 52.0, 53.0, 54.0, 55.0], dtype=float),
    weights=np.array([0.04, 0.10, 0.24, 0.48, 0.10, 0.04], dtype=float),
    freq_a_sec=5.0e13,
    default_hi=750.0,
    oil_fraction=0.90,
)

BMOD_LLNL_TYPE_II = KineticPreset(
    name="Type II (BMOD-1D LLNL)",
    e_kcal=np.array([48.0, 50.0, 51.0, 52.0, 53.0, 54.0, 56.0], dtype=float),
    weights=np.array([0.04, 0.18, 0.36, 0.22, 0.10, 0.06, 0.04], dtype=float),
    freq_a_sec=3.0e13,
    default_hi=550.0,
    oil_fraction=0.80,
)

BMOD_LLNL_TYPE_III = KineticPreset(
    name="Type III (BMOD-1D LLNL)",
    e_kcal=np.array([48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 64.0], dtype=float),
    weights=np.array([0.04, 0.10, 0.18, 0.24, 0.18, 0.12, 0.08, 0.04, 0.02], dtype=float),
    freq_a_sec=1.6e13,
    default_hi=200.0,
    oil_fraction=0.25,
)

TISSOT_1987_GREEN_RIVER = KineticPreset(
    name="Type I (Tissot '87 Green River)",
    e_kcal=np.array([49.0, 51.0, 53.0, 55.0, 56.0], dtype=float),
    weights=np.array([0.07, 0.12, 0.72, 0.06, 0.03], dtype=float),
    freq_a_sec=1.24e14,
    default_hi=750.0,
    oil_fraction=0.90,
)

TISSOT_1987_PARIS_BASIN = KineticPreset(
    name="Type II (Tissot '87 Paris Basin)",
    e_kcal=np.array([44.0, 46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 58.0], dtype=float),
    weights=np.array([0.02, 0.05, 0.14, 0.38, 0.24, 0.10, 0.05, 0.02], dtype=float),
    freq_a_sec=3.0e13,
    default_hi=550.0,
    oil_fraction=0.80,
)

TISSOT_1987_MONTEREY = KineticPreset(
    name="Type II-S (Tissot '87 Monterey)",
    e_kcal=np.array([40.0, 42.0, 44.0, 46.0, 48.0, 50.0, 52.0, 54.0], dtype=float),
    weights=np.array([0.04, 0.10, 0.22, 0.28, 0.18, 0.10, 0.05, 0.03], dtype=float),
    freq_a_sec=3.0e13,
    default_hi=600.0,
    oil_fraction=0.85,
)

TISSOT_1987_KIRKUK = KineticPreset(
    name="Type II-S (Tissot '87 Kirkuk)",
    e_kcal=np.array([42.0, 44.0, 46.0, 48.0, 50.0, 52.0, 54.0, 56.0], dtype=float),
    weights=np.array([0.03, 0.08, 0.18, 0.30, 0.22, 0.11, 0.05, 0.03], dtype=float),
    freq_a_sec=3.0e13,
    default_hi=580.0,
    oil_fraction=0.82,
)

TISSOT_1987_MAHAKAM = KineticPreset(
    name="Type III (Tissot '87 Mahakam Delta)",
    e_kcal=np.array([46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 64.0, 68.0], dtype=float),
    weights=np.array([0.02, 0.05, 0.10, 0.16, 0.22, 0.18, 0.12, 0.08, 0.05, 0.02], dtype=float),
    freq_a_sec=1.6e13,
    default_hi=200.0,
    oil_fraction=0.20,
)

KINETIC_PRESETS: dict[str, KineticPreset] = {
    "Type I (BMOD-1D LLNL)": BMOD_LLNL_TYPE_I,
    "Type II (BMOD-1D LLNL)": BMOD_LLNL_TYPE_II,
    "Type III (BMOD-1D LLNL)": BMOD_LLNL_TYPE_III,
    "Type I (Tissot '87 Green River)": TISSOT_1987_GREEN_RIVER,
    "Type II (Tissot '87 Paris Basin)": TISSOT_1987_PARIS_BASIN,
    "Type II-S (Tissot '87 Monterey)": TISSOT_1987_MONTEREY,
    "Type II-S (Tissot '87 Kirkuk)": TISSOT_1987_KIRKUK,
    "Type III (Tissot '87 Mahakam Delta)": TISSOT_1987_MAHAKAM,
    "Type I (Burnham '89)": BURNHAM_1989_TYPE_I,
    "Type II (Burnham '89)": BURNHAM_1989_TYPE_II,
    "Type III (Burnham '89)": BURNHAM_1989_TYPE_III,
}


def build_kinetic_presets(overrides: dict | None = None) -> dict[str, KineticPreset]:
    """Merge user-edited or custom kinetic presets onto standard Burnham '89 presets."""
    presets = dict(KINETIC_PRESETS)
    if isinstance(overrides, dict):
        for name, raw in overrides.items():
            if isinstance(raw, dict) and "e_kcal" in raw and "weights" in raw:
                presets[str(name)] = KineticPreset.from_dict(str(name), raw)
    return presets


def kinetic_presets_to_dict(presets: dict[str, KineticPreset] | None = None) -> dict[str, dict]:
    src = presets if presets is not None else KINETIC_PRESETS
    return {name: preset.to_dict() for name, preset in src.items()}


# Secondary oil-to-gas cracking parallel first-order kinetics (Burnham / Behar standard)
OIL_CRACK_E_KCAL = np.array([54.0, 56.0, 58.0, 60.0, 62.0], dtype=float)
OIL_CRACK_WEIGHTS = np.array([0.08, 0.22, 0.40, 0.22, 0.08], dtype=float)
OIL_CRACK_A_SEC = 1.0e13     # s^-1
OIL_CRACK_GAS_YIELD = 0.72   # mass fraction of cracked oil converted to gas (rest coke/pyrobitumen)
RHO_GAS_RES = 220.0          # kg/m^3 effective deep reservoir gas density
RHO_COKE = 1350.0            # kg/m^3 pyrobitumen / coke density


def _channel_oil_fractions(e_kcal: np.ndarray, weights: np.ndarray, target_oil_frac: float) -> np.ndarray:
    """Assign per-channel oil fractions so lower-E channels skew oily while sum(w*f_oil) == target_oil_frac."""
    f = float(np.clip(target_oil_frac, 0.0, 1.0))
    n = len(e_kcal)
    if n <= 1 or f <= 1e-6 or f >= 1.0 - 1e-6:
        return np.full(n, f, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / max(float(np.sum(w)), 1e-12)
    e_span = max(float(np.max(e_kcal) - np.min(e_kcal)), 1e-6)
    e_mean = float(np.sum(w * e_kcal))
    # Gentle negative slope with E: lower activation energy produces slightly more oil, higher E more gas
    raw = np.clip(f - 0.35 * min(f, 1.0 - f) * ((e_kcal - e_mean) / (0.5 * e_span)), 0.0, 1.0)
    # Exact projection so weighted mean equals target_oil_frac
    for _ in range(8):
        cur = float(np.sum(w * raw))
        err = f - cur
        if abs(err) < 1e-10:
            break
        raw = np.clip(raw + err, 0.0, 1.0)
    return raw


class KerogenKinetics:
    """Tracks kerogen TR, primary oil & gas generation, secondary oil cracking, expulsion, and Q_hc."""

    def __init__(self, n_nodes: int, preset: KineticPreset = BURNHAM_1989_TYPE_II):
        self.preset = preset
        self.remaining = np.ones((n_nodes, len(preset.e_kcal)), dtype=float)
        self.prev_tr = np.zeros(n_nodes, dtype=float)
        self.prev_primary_oil_tr = np.zeros(n_nodes, dtype=float)
        self.prev_primary_gas_tr = np.zeros(n_nodes, dtype=float)
        self.oil_crack_remaining = np.ones((n_nodes, len(OIL_CRACK_E_KCAL)), dtype=float)
        self.prev_oil_crack_tr = np.zeros(n_nodes, dtype=float)
        self.cum_cracked_oil = np.zeros(n_nodes, dtype=float)
        self.cum_sec_gas = np.zeros(n_nodes, dtype=float)
        self._oil_w = preset.weights * _channel_oil_fractions(preset.e_kcal, preset.weights, preset.oil_fraction)
        self._gas_w = preset.weights - self._oil_w

    def resize_append(self, n_new: int) -> None:
        if n_new > 0:
            self.remaining = np.vstack([self.remaining, np.ones((n_new, len(self.preset.e_kcal)), dtype=float)])
            self.prev_tr = np.concatenate([self.prev_tr, np.zeros(n_new, dtype=float)])
            self.prev_primary_oil_tr = np.concatenate([self.prev_primary_oil_tr, np.zeros(n_new, dtype=float)])
            self.prev_primary_gas_tr = np.concatenate([self.prev_primary_gas_tr, np.zeros(n_new, dtype=float)])
            self.oil_crack_remaining = np.vstack([self.oil_crack_remaining, np.ones((n_new, len(OIL_CRACK_E_KCAL)), dtype=float)])
            self.prev_oil_crack_tr = np.concatenate([self.prev_oil_crack_tr, np.zeros(n_new, dtype=float)])
            self.cum_cracked_oil = np.concatenate([self.cum_cracked_oil, np.zeros(n_new, dtype=float)])
            self.cum_sec_gas = np.concatenate([self.cum_sec_gas, np.zeros(n_new, dtype=float)])

    def step(
        self,
        t_start_c: np.ndarray,
        t_end_c: np.ndarray,
        dt_ma: float,
        toc_wt_pct: np.ndarray,
        hi_mg_g: np.ndarray,
        phi: np.ndarray,
        rho_matrix: np.ndarray,
        expulsion_sat_threshold: float = 0.20,
        enable_oil_cracking: bool = True,
    ) -> dict[str, np.ndarray]:
        """Advance primary kerogen & secondary oil-cracking kinetics by dt_ma."""
        self.remaining = _integrate_parallel_step(
            self.remaining, t_start_c, t_end_c, dt_ma, self.preset.e_kcal, self.preset.freq_a_sec
        )
        converted = 1.0 - self.remaining
        tr = np.clip(np.dot(converted, self.preset.weights), 0.0, 1.0)
        oil_tr = np.clip(np.dot(converted, self._oil_w), 0.0, 1.0)
        gas_tr = np.clip(tr - oil_tr, 0.0, 1.0)

        dtr = np.maximum(tr - self.prev_tr, 0.0)
        doil_tr = np.maximum(oil_tr - self.prev_primary_oil_tr, 0.0)
        dgas_tr = np.maximum(gas_tr - self.prev_primary_gas_tr, 0.0)
        # Keep exact conservation doil_tr + dgas_tr == dtr
        d_sum = doil_tr + dgas_tr
        scale_d = np.divide(dtr, d_sum, out=np.ones_like(dtr), where=d_sum > 1e-15)
        doil_tr *= scale_d
        dgas_tr *= scale_d

        self.prev_tr = tr.copy()
        self.prev_primary_oil_tr = oil_tr.copy()
        self.prev_primary_gas_tr = gas_tr.copy()

        # Active source-rock mask
        is_src = (toc_wt_pct > 0.0) & (hi_mg_g > 0.0)
        tr_eff = np.where(is_src, tr, 0.0)
        dtr_eff = np.where(is_src, dtr, 0.0)
        oil_tr_eff = np.where(is_src, oil_tr, 0.0)
        gas_tr_eff = np.where(is_src, gas_tr, 0.0)
        doil_tr_eff = np.where(is_src, doil_tr, 0.0)
        dgas_tr_eff = np.where(is_src, dgas_tr, 0.0)

        # Cumulative primary generated hydrocarbon: mg HC / g TOC
        gen_mg_g_toc = tr_eff * hi_mg_g
        primary_oil_gen = oil_tr_eff * hi_mg_g
        primary_gas_gen = gas_tr_eff * hi_mg_g
        d_primary_oil = doil_tr_eff * hi_mg_g
        d_primary_gas = dgas_tr_eff * hi_mg_g

        gen_rate = np.where(dt_ma > 0.0, (dtr_eff * hi_mg_g) / max(dt_ma, 1e-9), 0.0)

        # Mass of HC generated per m^3 of bulk rock
        solid_mass_per_m3 = (1.0 - phi) * rho_matrix
        hc_mass_per_m3 = solid_mass_per_m3 * (toc_wt_pct * 1e-2) * (gen_mg_g_toc * 1e-3)
        hc_vol_per_m3 = hc_mass_per_m3 / self.preset.rho_hc

        # Saturation-threshold expulsion model
        pore_vol_capacity = np.maximum(phi, 1e-4) * expulsion_sat_threshold
        expelled_vol_per_m3 = np.maximum(hc_vol_per_m3 - pore_vol_capacity, 0.0)
        expel_frac = np.divide(
            expelled_vol_per_m3,
            hc_vol_per_m3,
            out=np.zeros_like(hc_vol_per_m3),
            where=hc_vol_per_m3 > 1e-12,
        )
        expelled_mg_g_toc = gen_mg_g_toc * expel_frac
        retained_mg_g_toc = gen_mg_g_toc - expelled_mg_g_toc
        oil_expelled = primary_oil_gen * expel_frac
        gas_expelled = primary_gas_gen * expel_frac

        # Optional secondary cracking of retained liquid oil into gas + coke at high T (>~150 C)
        d_cracked_oil = np.zeros_like(gen_mg_g_toc)
        d_sec_gas = np.zeros_like(gen_mg_g_toc)
        if enable_oil_cracking and len(self.oil_crack_remaining) == len(gen_mg_g_toc):
            self.oil_crack_remaining = _integrate_parallel_step(
                self.oil_crack_remaining, t_start_c, t_end_c, dt_ma, OIL_CRACK_E_KCAL, OIL_CRACK_A_SEC
            )
            crack_tr = np.clip(np.dot(1.0 - self.oil_crack_remaining, OIL_CRACK_WEIGHTS), 0.0, 1.0)
            d_crack_tr = np.maximum(crack_tr - self.prev_oil_crack_tr, 0.0)
            rem_unreacted = np.maximum(1.0 - self.prev_oil_crack_tr, 1e-6)
            step_crack_frac = np.clip(d_crack_tr / rem_unreacted, 0.0, 1.0)
            self.prev_oil_crack_tr = crack_tr.copy()

            retained_oil_avail = np.maximum(primary_oil_gen - oil_expelled - self.cum_cracked_oil, 0.0)
            d_cracked_oil = np.where(is_src, retained_oil_avail * step_crack_frac, 0.0)
            d_sec_gas = d_cracked_oil * OIL_CRACK_GAS_YIELD
            self.cum_cracked_oil = self.cum_cracked_oil + d_cracked_oil
            self.cum_sec_gas = self.cum_sec_gas + d_sec_gas

        oil_gen_net = np.maximum(primary_oil_gen - self.cum_cracked_oil, 0.0)
        gas_gen_total = primary_gas_gen + self.cum_sec_gas
        gas_expelled_total = gas_expelled + self.cum_sec_gas * np.maximum(expel_frac, 0.5)
        oil_gen_rate = np.where(dt_ma > 0.0, d_primary_oil / max(dt_ma, 1e-9), 0.0)
        gas_gen_rate = np.where(dt_ma > 0.0, (d_primary_gas + d_sec_gas) / max(dt_ma, 1e-9), 0.0)

        # Incremental fluid volume expansion source term Q_hc (1/s)
        delta_hc_mass_per_m3 = solid_mass_per_m3 * (toc_wt_pct * 1e-2) * (dtr_eff * hi_mg_g * 1e-3)
        net_vol_expansion = delta_hc_mass_per_m3 * max(1.0 / self.preset.rho_hc - 1.0 / self.preset.rho_kerogen, 0.0)
        if enable_oil_cracking:
            # Oil -> gas + coke expansion (1 kg oil -> 0.72 kg gas @ 220 kg/m3 + 0.28 kg coke @ 1350 kg/m3)
            delta_crack_mass = solid_mass_per_m3 * (toc_wt_pct * 1e-2) * (d_cracked_oil * 1e-3)
            crack_specific_dv = max(
                (OIL_CRACK_GAS_YIELD / RHO_GAS_RES) + ((1.0 - OIL_CRACK_GAS_YIELD) / RHO_COKE) - (1.0 / self.preset.rho_hc),
                0.0,
            )
            net_vol_expansion = net_vol_expansion + delta_crack_mass * crack_specific_dv

        dt_sec = max(dt_ma * SEC_PER_MA, 1.0)
        hc_source_rate_s = net_vol_expansion / dt_sec

        return {
            "tr": tr_eff,
            "dtr": dtr_eff,
            "gen_mg_g_toc": gen_mg_g_toc,
            "gen_rate_mg_g_toc_ma": gen_rate,
            "expelled_mg_g_toc": expelled_mg_g_toc,
            "retained_mg_g_toc": retained_mg_g_toc,
            "oil_gen_mg_g_toc": oil_gen_net,
            "gas_gen_mg_g_toc": gas_gen_total,
            "sec_gas_mg_g_toc": self.cum_sec_gas.copy(),
            "oil_gen_rate_mg_g_toc_ma": oil_gen_rate,
            "gas_gen_rate_mg_g_toc_ma": gas_gen_rate,
            "oil_expelled_mg_g_toc": oil_expelled,
            "gas_expelled_mg_g_toc": gas_expelled_total,
            "hc_source_rate_s": hc_source_rate_s,
        }
