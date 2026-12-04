"""Underground Laboratory Target Card for Superheavy Dark-Sector Cores (v1.0.0).

Computes exact local kinematics, detector transit rates, low-velocity non-relativistic
stopping powers (NO high-speed Bethe-Bloch!), falsification thresholds, and eps = 0
pure-gravity impulses for M in [108.6, 127.4] ug at e_D = e_EM:

  - Branch A (Effective Visible Millicharge Z_1 = q_eff / e_EM):
      Low-velocity Lindhard-Scharff electronic stopping + screened Thomas-Fermi
      nuclear elastic stopping (smooth ZBL classical <-> quantum Born crossover),
      with species-split Birks quenching in CH2 (q_nr = 0.12 for 1H, q_nr = 0.04 for 12C).
      Two portal mappings:
        (i) Weakly coupled magnetic monopole (e_D = e_EM, alpha_D = alpha_EM) + Witten-effect
            portal (theta * e_EM * e_D / (16*pi^2) * (F*F_D_tilde + F_D*F_tilde)) -> Z_1 = theta/(2*pi),
            avoiding strong coupling completely.
        (ii) Dual dark-electric core preserving M in [108.6, 127.4] ug has q_D = g_D = 2*pi/e_EM
            ~ 68.5*e_EM -> Z_1 = eps_kin / (2*alpha_EM) ~ 68.5*eps_kin, with alpha_D^dual
            = 1/(4*alpha_EM) ~ 34.3 placing perturbative 1e-25 eV screening in a strongly coupled regime.
  - Branch B (Massless Dark-Magnetic Core, g_eff = eps * 2*pi/e_D = eps * g_Dirac):
      Low-velocity Ahlen-Kinoshita Fermi-gas electronic stopping + gap-free
      nuclear magnetic-dipole elastic stopping (with explicit insulator band-gap,
      Drell level-crossing turn-off, and Dirac-string quantization caveats).
  - Labs evaluated:
      (a) JUNO (R = 17.7 m liquid scintillator, A_proj = pi*R^2 ~ 984 m^2):
          Optimistic floor (1.0 MeV_ee, gap-free electronic + zero dark noise) AND
          Conservative slow-track row (20.0 MeV_ee, species-split quenched nuclear recoils only),
      (b) LZ / XENONnT inner LXe TPC (A_proj = 1.7 m^2) vs. LZ Gd-LS outer detector
          (A_proj = 12.8 m^2, opt.) vs. full outer water tank (A_proj ~ 58-113 m^2),
      (c) Paleo-detectors (100 cm^2 mica/halite slab -> Cauchy A_proj = A/2 = 50 cm^2 over 500 Myr:
          classic chemical-etch threshold vs. modern nanometer recoil-chain threshold),
      (d) Windchime-class 1 m^3 accelerometer array (pure gravity delta_v at b = 1 cm, eps = 0).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy.optimize import brentq

# Exact physical constants (CGS / eV / MeV)
ALPHA_EM: float = 1.0 / 137.035999084
E_EM_HL: float = math.sqrt(4.0 * math.pi * ALPHA_EM)
G_DIRAC_OVER_E: float = 1.0 / (2.0 * ALPHA_EM)  # ~68.5180
ALPHA_D_DUAL: float = 1.0 / (4.0 * ALPHA_EM)    # ~34.2590 (strongly coupled dual electric regime)
M_PL_G: float = 2.176434e-5
HBAR_C_MEV_CM: float = 1.973269804e-11
A0_CM: float = 5.291772109e-9
HARTREE_EV: float = 27.211386245
C_CMS: float = 2.99792458e10
V_BOHR_CMS: float = ALPHA_EM * C_CMS  # 2,187.69 km/s
M_E_MEV: float = 0.51099895
M_P_MEV: float = 938.272088
AMU_MEV: float = 931.494102
N_AVOGADRO: float = 6.02214076e23
G_CGS: float = 6.67430e-8
GEV_TO_G: float = 1.78266192e-24
SEC_PER_YR: float = 3.15576e7
POISSON_90CL: float = -math.log(0.10)  # 2.302585093 expected events for 90% CL exclusion

# Sub-extremal dark-sector core mass window at e_D = e_EM (computed dynamically from M_ext)
M_EXT_EEM_UG: float = (math.sqrt(math.pi) / E_EM_HL) * M_PL_G * 1.0e6  # 127.389 ug
WINNER1_M_MIN_UG: float = 0.8527 * M_EXT_EEM_UG       # 108.62 ug (gentle-wall NEC floor)
WINNER1_M_CONV_MAX_UG: float = 0.9573 * M_EXT_EEM_UG  # 121.95 ug (gentle convex-wall ceiling)
WINNER1_M_MAX_UG: float = M_EXT_EEM_UG                # 127.39 ug (M_hat -> 1.0^- reflex-corner ceiling)

RHO_DM_CANONICAL_GEV_CM3: float = 0.30
V0_HALO_KMS: float = 220.0
V_EARTH_MEAN_KMS: float = 260.0   # Benchmark Earth-frame <v> in [250, 270] km/s

# Target detector materials: (symbol, Z, A, stoichiometry, rms nuclear magnetic moment in mu_N, species q_nr)
TARGET_MATERIALS: Dict[str, Dict[str, Any]] = {
    "ch2_scint": {
        "name": "Liquid Scintillator (CH2)",
        "rho_gcm3": 0.86,
        "mol_mass": 14.027,
        "band_gap_ev": 4.5,
        "quench_nr": 0.12,  # 1H benchmark; species-split q_nr below applies 0.04 to 12C (<= 16.8 keV)
        "atoms": [
            ("C", 6, 12.011, 1.0, 0.0, 0.04),
            ("H", 1, 1.008, 2.0, 2.7928, 0.12),
        ],
    },
    "lxe": {
        "name": "Liquid Xenon (LXe)",
        "rho_gcm3": 2.90,
        "mol_mass": 131.293,
        "band_gap_ev": 9.28,
        "quench_nr": 0.18,  # Lindhard/NEST nuclear-recoil scintillation/charge quenching
        "atoms": [
            # Natural Xe: 26.4% 129Xe (mu=-0.778 mu_N), 21.2% 131Xe (mu=+0.692 mu_N)
            ("Xe", 54, 131.293, 1.0, math.sqrt(0.264 * (0.778 ** 2) + 0.212 * (0.692 ** 2)), 0.18),
        ],
    },
    "mica": {
        "name": "Muscovite Mica [KAl2(AlSi3O10)(OH)2]",
        "rho_gcm3": 2.83,
        "mol_mass": 398.31,
        "band_gap_ev": 7.8,
        "quench_nr": 1.0,  # Nuclear elastic recoils create crystal lattice defects directly
        "atoms": [
            ("K", 19, 39.098, 1.0, 0.3915, 1.0),
            ("Al", 13, 26.982, 3.0, 3.6415, 1.0),
            ("Si", 14, 28.085, 3.0, 0.12, 1.0),
            ("O", 8, 15.999, 12.0, 0.0, 1.0),
            ("H", 1, 1.008, 2.0, 2.7928, 1.0),
        ],
    },
}


def compute_local_knot_kinematics(
    m_min_ug: float = WINNER1_M_MIN_UG,
    m_max_ug: float = WINNER1_M_MAX_UG,
    rho_dm_gev_cm3: float = RHO_DM_CANONICAL_GEV_CM3,
    v0_kms: float = V0_HALO_KMS,
    v_mean_kms: float = V_EARTH_MEAN_KMS,
) -> Dict[str, Any]:
    """Compute local number density n, mean inter-knot spacing, crossing flux Phi = n*<v>, and kinetic energy."""
    rho_gcm3 = float(rho_dm_gev_cm3) * GEV_TO_G
    m_mid_ug = 0.5 * (float(m_min_ug) + float(m_max_ug))

    def _point(m_ug: float) -> Dict[str, float]:
        m_g = float(m_ug) * 1.0e-6
        n_cm3 = rho_gcm3 / m_g
        n_km3 = n_cm3 * 1.0e15
        spacing_km = (1.0 / n_km3) ** (1.0 / 3.0)
        v_cms = float(v_mean_kms) * 1.0e5
        v0_cms = float(v0_kms) * 1.0e5
        phi_cm2_s = n_cm3 * v_cms
        phi_cm2_yr = phi_cm2_s * SEC_PER_YR
        phi_m2_yr = phi_cm2_yr * 1.0e4
        phi_v0_m2_yr = (n_cm3 * v0_cms * SEC_PER_YR) * 1.0e4
        e_kin_erg = 0.5 * m_g * (v_cms ** 2)
        e_kin_j = e_kin_erg * 1.0e-7
        e_kin_mev = e_kin_erg / 1.602176634e-6
        return {
            "M_ug": float(m_ug),
            "M_g": m_g,
            "n_cm3": n_cm3,
            "n_km3": n_km3,
            "mean_spacing_km": spacing_km,
            "phi_earth_cm2_s": phi_cm2_s,
            "phi_earth_cm2_yr": phi_cm2_yr,
            "phi_earth_m2_yr": phi_m2_yr,
            "phi_v0_m2_yr": phi_v0_m2_yr,
            "E_kin_J": e_kin_j,
            "E_kin_MeV": e_kin_mev,
        }

    pt_lo = _point(m_min_ug)
    pt_mid = _point(m_mid_ug)
    pt_hi = _point(m_max_ug)

    # Check Earth overburden transparency even at maximum eps = 1.0 (~500 MeV/cm in rock over 1.27e9 cm diameter)
    earth_loss_max_mev = 500.0 * 1.2742e9
    earth_energy_loss_frac_eps1 = earth_loss_max_mev / pt_lo["E_kin_MeV"]

    beta_earth = (float(v_mean_kms) * 1.0e5) / C_CMS
    return {
        "rho_dm_gev_cm3": float(rho_dm_gev_cm3),
        "rho_dm_gcm3": rho_gcm3,
        "v0_kms": float(v0_kms),
        "v_gal_maxwell_mean_kms": (2.0 / math.sqrt(math.pi)) * float(v0_kms),
        "v_earth_mean_kms": float(v_mean_kms),
        "beta_earth": beta_earth,
        "max_elastic_electron_transfer_ev": 2.0 * (M_E_MEV * 1.0e6) * (beta_earth ** 2),
        "v_over_v_bohr": (float(v_mean_kms) * 1.0e5) / V_BOHR_CMS,
        "bethe_bloch_invalid": bool((float(v_mean_kms) * 1.0e5) < 0.5 * V_BOHR_CMS),
        "mass_range_ug": [float(m_min_ug), float(m_max_ug)],
        "at_M_min": pt_lo,
        "at_M_mid": pt_mid,
        "at_M_max": pt_hi,
        "earth_diameter_max_energy_loss_frac_at_eps1": earth_energy_loss_frac_eps1,
        "earth_transparent_4pi": bool(earth_energy_loss_frac_eps1 < 1.0e-3),
    }


def compute_low_velocity_stopping_power(
    material_key: str,
    eps: float,
    v_kms: float = V_EARTH_MEAN_KMS,
) -> Dict[str, Any]:
    """Compute exact low-velocity stopping power dE/dx (MeV/cm) for BOTH Winner #1 branches.

    Uses physically valid low-velocity (v << v_Bohr) theory (never high-speed Bethe-Bloch):
      - Branch A (Screened Dual Dark-Electric Knot, Z1 = eps):
          Lindhard-Scharff electronic stopping (Z1^2 * v/v_Bohr) + screened Thomas-Fermi
          nuclear elastic stopping (smooth ZBL classical <-> quantum Born crossover).
      - Branch B (Massless Dark-Magnetic Knot, g_eff = eps * g_Dirac):
          Ahlen-Kinoshita (1982) Fermi-gas electronic magnetic stopping (eps^2 * beta) +
          gap-free nuclear magnetic-dipole elastic stopping on spin-nonzero nuclei.
    """
    if material_key not in TARGET_MATERIALS:
        raise ValueError(f"Unknown material '{material_key}'. Valid: {list(TARGET_MATERIALS)}")
    ep = abs(float(eps))
    mat = TARGET_MATERIALS[material_key]
    v_cms = float(v_kms) * 1.0e5
    beta = v_cms / C_CMS
    n_mol = (float(mat["rho_gcm3"]) / float(mat["mol_mass"])) * N_AVOGADRO
    q_nr = float(mat["quench_nr"])

    # --- Branch A: Model-Independent Visible Electric Millicharge (Z_1 = q_eff / e_EM) ---
    # Evaluated at Z_1 = ep (maps to theta/(2*pi) on weakly coupled magnetic monopole via Witten effect,
    # or eps_kin/(2*alpha_EM) ~ 68.5*eps_kin on the strongly coupled dual dark-electric branch).
    dedx_a_elec = 0.0
    dedx_a_nuc = 0.0
    dedx_a_q_nuc = 0.0
    e2_mev_cm = ALPHA_EM * HBAR_C_MEV_CM
    if ep > 0.0:
        z1 = ep
        for _sym, z2, a2, mult, _mu_nm, q_sp in mat["atoms"]:
            n_a = n_mol * mult
            # 1. Low-velocity Lindhard-Scharff electronic stopping (bare point millicharge Z1^2 scaling)
            s_e_ev_cm2 = (
                8.0 * math.pi * HARTREE_EV * (A0_CM ** 2)
                * (z1 * z1 * z2) / ((z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0)) ** 1.5)
                * (v_cms / V_BOHR_CMS)
            )
            dedx_a_elec += n_a * s_e_ev_cm2 * 1.0e-6

            # 2. Screened Thomas-Fermi nuclear elastic stopping (ZBL <-> Born crossover)
            m2_mev = a2 * AMU_MEV
            a_tf_cm = 0.8853 * A0_CM / (
                ((z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0)) ** 0.5) if z1 > 0.1 else (z2 ** (1.0 / 3.0))
            )
            r_nuc_cm = 1.2e-13 * (a2 ** (1.0 / 3.0))
            e_cm_mev = 0.5 * m2_mev * (beta ** 2)
            eps_lss = (a_tf_cm * e_cm_mev) / max(z1 * z2 * e2_mev_cm, 1.0e-45)
            if eps_lss <= 30.0:
                sn_zbl = (0.5 * math.log(1.0 + 1.1383 * eps_lss)) / (
                    eps_lss + 0.01321 * (eps_lss ** 0.21226) + 0.19593 * math.sqrt(eps_lss)
                )
            else:
                sn_zbl = math.log(eps_lss) / (2.0 * eps_lss)
            dedx_zbl = n_a * (4.0 * math.pi * a_tf_cm * z1 * z2 * e2_mev_cm) * sn_zbl

            q_max_mev = min(2.0 * m2_mev * beta, math.sqrt(3.0) * HBAR_C_MEV_CM / r_nuc_cm)
            xi = (q_max_mev * a_tf_cm) / HBAR_C_MEV_CM
            born_log = 0.5 * (math.log(1.0 + xi * xi) - (xi * xi) / (1.0 + xi * xi))
            dedx_born = n_a * (4.0 * math.pi * ((z1 * z2 * e2_mev_cm) ** 2)) / (m2_mev * beta * beta) * born_log
            da_sp = min(dedx_zbl, dedx_born)
            dedx_a_nuc += da_sp
            dedx_a_q_nuc += float(q_sp) * da_sp

    dedx_a_tot = dedx_a_elec + dedx_a_nuc
    dedx_a_vis = dedx_a_elec + dedx_a_q_nuc

    # --- Branch B: Massless Dark-Magnetic Monopole (g_eff = eps * g_Dirac) ---
    n_e_tot = sum(n_mol * mult * z2 for _sym, z2, _a2, mult, _mu, _q in mat["atoms"])
    k_f_cm_inv = (3.0 * (math.pi ** 2) * n_e_tot) ** (1.0 / 3.0)
    beta_f = (HBAR_C_MEV_CM * k_f_cm_inv) / M_E_MEV
    c_ak = max(0.5, math.log(2.0 * k_f_cm_inv * A0_CM) - 0.5)

    # Ahlen-Kinoshita (1982) Fermi-gas electronic magnetic stopping
    dedx_b_ak_elec = (
        (0.5 * math.pi * n_e_tot * (ep ** 2) * (HBAR_C_MEV_CM ** 2)) / M_E_MEV
        * (beta / beta_f)
        * c_ak
    )

    # Gap-free nuclear magnetic-dipole elastic stopping on spin-nonzero nuclei
    dedx_b_nuc_dip = 0.0
    dedx_b_q_nuc_dip = 0.0
    if ep > 0.0:
        for _sym, _z2, a2, mult, mu_nm, q_sp in mat["atoms"]:
            if mu_nm <= 0.0:
                continue
            n_a = n_mol * mult
            m2_mev = a2 * AMU_MEV
            r_nuc_cm = 1.2e-13 * (a2 ** (1.0 / 3.0))
            q_max_mev = min(2.0 * m2_mev * beta, math.sqrt(3.0) * HBAR_C_MEV_CM / r_nuc_cm)
            mu_g = mu_nm * (0.25 * ep) * (HBAR_C_MEV_CM ** 2) / M_P_MEV
            db_sp = (
                n_a * (math.pi / 3.0) * (mu_g ** 2) * (q_max_mev ** 2)
                / (m2_mev * (beta ** 2) * (HBAR_C_MEV_CM ** 2))
            )
            dedx_b_nuc_dip += db_sp
            dedx_b_q_nuc_dip += float(q_sp) * db_sp

    dedx_b_tot = dedx_b_ak_elec + dedx_b_nuc_dip
    dedx_b_vis = dedx_b_ak_elec + dedx_b_q_nuc_dip

    return {
        "material": material_key,
        "material_name": mat["name"],
        "eps": ep,
        "Z1": ep,
        "v_kms": float(v_kms),
        "beta": beta,
        "branch_a_dual_electric": {
            "Z1_effective_millicharge": ep,
            "theta_witten_equiv": 2.0 * math.pi * ep,
            "eps_kin_dual_electric_equiv": ep / G_DIRAC_OVER_E,
            "dual_electric_alpha_D": ALPHA_D_DUAL,
            "dE_dx_elec_mev_cm": dedx_a_elec,
            "dE_dx_nuc_mev_cm": dedx_a_nuc,
            "dE_dx_quenched_nuc_mev_ee_cm": dedx_a_q_nuc,
            "dE_dx_total_mev_cm": dedx_a_tot,
            "dE_dx_visible_mev_ee_cm": dedx_a_vis,
            "portal_mapping_note": (
                "Z_1 = q_eff/e_EM maps directly to theta/(2*pi) on a weakly coupled magnetic monopole "
                "(e_D = e_EM) via the Witten-effect portal (theta*e_EM*e_D/(16*pi^2))*(F*F_D_tilde + F_D*F_tilde), "
                "avoiding strong coupling; on a dual dark-electric core preserving M in [108.6, 127.4] ug, "
                "q_D = g_D = 2*pi/e_EM ~ 68.5*e_EM gives Z_1 = eps_kin/(2*alpha_EM) ~ 68.5*eps_kin in the "
                "strongly coupled regime alpha_D^dual = 1/(4*alpha_EM) ~ 34.3."
            ),
        },
        "branch_b_dark_magnetic": {
            "dE_dx_ak_elec_mev_cm": dedx_b_ak_elec,
            "dE_dx_nuc_dipole_mev_cm": dedx_b_nuc_dip,
            "dE_dx_quenched_nuc_mev_ee_cm": dedx_b_q_nuc_dip,
            "dE_dx_total_mev_cm": dedx_b_tot,
            "dE_dx_visible_mev_ee_cm": dedx_b_vis,
            "drell_level_crossing_active": bool(ep >= 0.1),
            "insulator_band_gap_caveat": (
                f"In insulators (gap ~{mat['band_gap_ev']:.1f} eV), Ahlen-Kinoshita Fermi-gas electronic "
                "stopping is an optimistic upper bound below beta ~ 1e-3 (Drell Zeeman level-crossing turns "
                "off for eps < 0.1); nuclear magnetic-dipole recoil is gap-free."
            ),
            "dirac_string_quantization_caveat": (
                "Under pure kinetic mixing with a massless dark photon, a fractional visible magnetic charge "
                "g_eff = eps * g_Dirac violates Dirac quantization with ordinary electrons (making its Dirac "
                "string Aharonov-Bohm observable); a string-free visible coupling instead requires magnetic/"
                "theta-mixing, inducing a standard electric millicharge via the Witten effect (mapping onto Branch A)."
            ),
        },
    }


def sweep_stopping_power_grid(
    eps_values: Sequence[float] = tuple(10.0 ** k for k in range(-10, 0)),
    v_kms: float = V_EARTH_MEAN_KMS,
) -> Dict[str, List[Dict[str, Any]]]:
    """Evaluate Branch A and Branch B low-velocity stopping power across eps in [1e-10, 1e-1]."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for mat_key in ("ch2_scint", "lxe", "mica"):
        out[mat_key] = [
            compute_low_velocity_stopping_power(mat_key, float(ep), v_kms=v_kms)
            for ep in eps_values
        ]
    return out


def compute_windchime_gravitational_impulse(
    m_ug: float,
    b_cm: float = 1.0,
    v_kms: float = V_EARTH_MEAN_KMS,
    m_sensor_mg: float = 1.0,
) -> Dict[str, float]:
    """Compute exact pure-gravity (eps = 0) impulse delta_v = 2*G*M/(b*v) on a Windchime accelerometer."""
    m_g = float(m_ug) * 1.0e-6
    v_cms = float(v_kms) * 1.0e5
    b = float(b_cm)
    dv_cms = (2.0 * G_CGS * m_g) / (b * v_cms)
    dv_ms = dv_cms * 1.0e-2
    a_peak_ms2 = (G_CGS * m_g / (b * b)) * 1.0e-2
    t_flyby_s = b / v_cms
    m_sens_kg = float(m_sensor_mg) * 1.0e-6
    dp_kg_ms = m_sens_kg * dv_ms
    hbar_si = 1.054571817e-34
    dp_sql_kg_ms = math.sqrt(hbar_si * m_sens_kg / t_flyby_s)
    return {
        "M_ug": float(m_ug),
        "b_cm": b,
        "v_kms": float(v_kms),
        "delta_v_cms": dv_cms,
        "delta_v_ms": dv_ms,
        "a_peak_ms2": a_peak_ms2,
        "t_flyby_ns": t_flyby_s * 1.0e9,
        "delta_p_1mg_kg_ms": dp_kg_ms,
        "sql_1mg_kg_ms": dp_sql_kg_ms,
        "signal_over_single_sensor_sql": dp_kg_ms / dp_sql_kg_ms,
    }


def _solve_eps_for_dedx_threshold(
    material_key: str,
    branch: str,
    metric_key: str,
    dedx_threshold_mev_cm: float,
    v_kms: float = V_EARTH_MEAN_KMS,
    eps_max: float = 0.1,
) -> Optional[float]:
    """Solve for minimum kinetic mixing eps in [1e-10, eps_max] clearing dedx_threshold_mev_cm."""
    def _val(ep: float) -> float:
        r = compute_low_velocity_stopping_power(material_key, ep, v_kms=v_kms)
        return float(r[branch][metric_key]) - float(dedx_threshold_mev_cm)

    if _val(eps_max) < 0.0:
        return None
    if _val(1.0e-10) >= 0.0:
        return 1.0e-10
    log_star = float(brentq(lambda lp: _val(10.0 ** lp), -10.0, math.log10(eps_max), xtol=1.0e-7))
    return 10.0 ** log_star


def build_underground_lab_target_card(
    m_min_ug: float = WINNER1_M_MIN_UG,
    m_max_ug: float = WINNER1_M_MAX_UG,
    rho_dm_gev_cm3: float = RHO_DM_CANONICAL_GEV_CM3,
    v0_kms: float = V0_HALO_KMS,
    v_mean_kms: float = V_EARTH_MEAN_KMS,
) -> Dict[str, Any]:
    """Build complete v1.0.0 Underground Lab Target Card (transits, dE/dx, Branch A Z_1_min, Branch B eps_min, Windchime impulse)."""
    kin = compute_local_knot_kinematics(
        m_min_ug=m_min_ug,
        m_max_ug=m_max_ug,
        rho_dm_gev_cm3=rho_dm_gev_cm3,
        v0_kms=v0_kms,
        v_mean_kms=v_mean_kms,
    )
    phi_hi = kin["at_M_min"]["phi_earth_m2_yr"]  # lighter knot => higher flux
    phi_mid = kin["at_M_mid"]["phi_earth_m2_yr"]
    phi_lo = kin["at_M_max"]["phi_earth_m2_yr"]  # heavier knot => lower flux
    v_cms = float(v_mean_kms) * 1.0e5

    def _transit_stats(a_proj_m2: float, exposure_yr: float) -> Dict[str, Any]:
        rate_lo = a_proj_m2 * phi_lo
        rate_mid = a_proj_m2 * phi_mid
        rate_hi = a_proj_m2 * phi_hi
        n_lo = rate_lo * exposure_yr
        n_mid = rate_mid * exposure_yr
        n_hi = rate_hi * exposure_yr
        yrs_for_90cl_mid = POISSON_90CL / rate_mid
        return {
            "A_proj_m2": float(a_proj_m2),
            "exposure_yr": float(exposure_yr),
            "transits_per_yr_range": [rate_lo, rate_hi],
            "transits_per_yr_mid": rate_mid,
            "expected_transits_range": [n_lo, n_hi],
            "expected_transits_mid": n_mid,
            "clears_2p3_across_full_band": bool(n_lo >= POISSON_90CL),
            "clears_2p3_at_midpoint": bool(n_mid >= POISSON_90CL),
            "years_needed_for_2p3_mid": yrs_for_90cl_mid,
        }

    # (a) JUNO: R = 17.7 m liquid scintillator sphere -> A_proj = pi*R^2 = 984.23 m^2, mean chord = 4/3 R = 23.6 m
    juno_r_m = 17.7
    juno_a = math.pi * (juno_r_m ** 2)
    juno_chord_cm = (4.0 / 3.0) * juno_r_m * 100.0
    juno_tr = _transit_stats(juno_a, 5.0)
    # (a1) JUNO Optimistic floor: 1.0 MeV_ee (~1,345 PE), gap-free Lindhard-Scharff electronic + nuclear, zero dark noise
    juno_dedx_thr = 1.0 / juno_chord_cm
    juno_eps_a = _solve_eps_for_dedx_threshold("ch2_scint", "branch_a_dual_electric", "dE_dx_visible_mev_ee_cm", juno_dedx_thr, v_mean_kms)
    juno_eps_b = _solve_eps_for_dedx_threshold("ch2_scint", "branch_b_dark_magnetic", "dE_dx_visible_mev_ee_cm", juno_dedx_thr, v_mean_kms)
    # (a2) JUNO Conservative (v0.9.1): 20.0 MeV_ee slow-track trigger, quenched nuclear recoils ONLY (q_nr * dE/dx_nuc)
    # At v = 260 km/s, 2*m_e*v^2 ~ 0.77 eV < ~3.5-4.5 eV organic gap, and ~18,000 PMTs at ~30 kHz yield ~49k dark hits over 90.8 us
    juno_cons_dedx_thr = 20.0 / juno_chord_cm
    juno_cons_eps_a = _solve_eps_for_dedx_threshold("ch2_scint", "branch_a_dual_electric", "dE_dx_quenched_nuc_mev_ee_cm", juno_cons_dedx_thr, v_mean_kms)
    juno_cons_eps_b = _solve_eps_for_dedx_threshold("ch2_scint", "branch_b_dark_magnetic", "dE_dx_quenched_nuc_mev_ee_cm", juno_cons_dedx_thr, v_mean_kms)
    juno_pmt_dark_hits = 18000.0 * 30000.0 * (juno_chord_cm / v_cms)

    # (b1) LZ / XENONnT Inner LXe TPC (A_proj = 1.7 m^2, chord ~ 100 cm, E_thr = 10 keV_ee = 0.01 MeV_ee)
    tpc_tr = _transit_stats(1.7, 5.0)
    tpc_dedx_thr = 0.01 / 100.0
    tpc_eps_a_energy = _solve_eps_for_dedx_threshold("lxe", "branch_a_dual_electric", "dE_dx_visible_mev_ee_cm", tpc_dedx_thr, v_mean_kms)
    tpc_eps_b_energy = _solve_eps_for_dedx_threshold("lxe", "branch_b_dark_magnetic", "dE_dx_visible_mev_ee_cm", tpc_dedx_thr, v_mean_kms)

    # (b2) LZ Gd-LS Scintillator Outer Detector (A_proj ~ 12.8 m^2, chord ~ 100 cm, E_thr = 0.2 MeV_ee)
    od_tr = _transit_stats(12.8, 5.0)
    od_dedx_thr = 0.2 / 100.0
    od_eps_a = _solve_eps_for_dedx_threshold("ch2_scint", "branch_a_dual_electric", "dE_dx_visible_mev_ee_cm", od_dedx_thr, v_mean_kms)
    od_eps_b = _solve_eps_for_dedx_threshold("ch2_scint", "branch_b_dark_magnetic", "dE_dx_visible_mev_ee_cm", od_dedx_thr, v_mean_kms)

    # (b3) LZ / XENONnT Full Outer Water Tank (A_proj = 57.9 m^2 for LZ water tank; XENONnT ~ 113 m^2)
    water_tr = _transit_stats(57.9, 5.0)

    # (c) Paleo-detectors: 100 cm^2 mica/halite slab over 500 Myr (isotropic two-sided <A_proj> = A/2 = 50 cm^2 = 5e-3 m^2)
    paleo_tr = _transit_stats(50.0e-4, 5.0e8)
    # Classic chemical-etch mica threshold (~2.4 GeV/(g/cm^2) = 6,800 MeV/cm nuclear stopping)
    paleo_etch_eps_a = _solve_eps_for_dedx_threshold("mica", "branch_a_dual_electric", "dE_dx_nuc_mev_cm", 6800.0, v_mean_kms, eps_max=0.1)
    paleo_etch_eps_b = _solve_eps_for_dedx_threshold("mica", "branch_b_dark_magnetic", "dE_dx_nuc_dipole_mev_cm", 6800.0, v_mean_kms, eps_max=0.1)
    # Modern nano-track paleo-detector (linear chain of >= 10 keV-scale nuclear recoils/mm => 0.1 MeV/cm nuclear)
    paleo_nano_eps_a = _solve_eps_for_dedx_threshold("mica", "branch_a_dual_electric", "dE_dx_nuc_mev_cm", 0.1, v_mean_kms, eps_max=0.1)
    paleo_nano_eps_b = _solve_eps_for_dedx_threshold("mica", "branch_b_dark_magnetic", "dE_dx_nuc_dipole_mev_cm", 0.1, v_mean_kms, eps_max=0.1)

    # (d) Windchime-class 1 m^3 accelerometer array (cube S = 6 m^2 => A_proj = S/4 = 1.5 m^2)
    wc_tr = _transit_stats(1.5, 5.0)
    wc_impulse_lo = compute_windchime_gravitational_impulse(m_min_ug, b_cm=1.0, v_kms=v_mean_kms)
    wc_impulse_mid = compute_windchime_gravitational_impulse(kin["at_M_mid"]["M_ug"], b_cm=1.0, v_kms=v_mean_kms)
    wc_impulse_hi = compute_windchime_gravitational_impulse(m_max_ug, b_cm=1.0, v_kms=v_mean_kms)
    wc_cube_side_for_90cl_5yr_m = math.sqrt((POISSON_90CL / (5.0 * phi_lo)) / 1.5)

    def _branch_a_portal_fields(z1_val: Optional[float]) -> Dict[str, Optional[float]]:
        if z1_val is None:
            return {
                "Z1_min_branch_a": None,
                "eps_min_branch_a": None,  # backward-compatible alias (= Z_1)
                "theta_witten_min_branch_a": None,
                "eps_kin_dual_min_branch_a": None,
            }
        return {
            "Z1_min_branch_a": float(z1_val),
            "eps_min_branch_a": float(z1_val),
            "theta_witten_min_branch_a": 2.0 * math.pi * float(z1_val),
            "eps_kin_dual_min_branch_a": float(z1_val) / G_DIRAC_OVER_E,
        }

    detectors = [
        {
            "id": "juno",
            "name": "JUNO Optimistic Floor (R = 17.7 m, 1.0 MeV_ee, Gap-Free Elec + Zero Dark Noise)",
            "material": "ch2_scint",
            "mean_chord_cm": juno_chord_cm,
            "transit_time_us": (juno_chord_cm / v_cms) * 1.0e6,
            "energy_threshold_desc": "Optimistic floor: 1.0 MeV_ee (~1,345 PE, Lindhard-Scharff + species-split nuclear, zero dark noise)",
            **juno_tr,
            **_branch_a_portal_fields(juno_eps_a),
            "eps_min_branch_b_ak": juno_eps_b,
            "falsification_status": "ACTIVE_FALSIFIER_5YR_OPTIMISTIC_FLOOR",
        },
        {
            "id": "juno_conservative",
            "name": "JUNO Conservative (R = 17.7 m, 20 MeV_ee Slow-Track, Species-Split Nuclear-Recoil Only)",
            "material": "ch2_scint",
            "mean_chord_cm": juno_chord_cm,
            "transit_time_us": (juno_chord_cm / v_cms) * 1.0e6,
            "pmt_dark_hits_over_transit": juno_pmt_dark_hits,
            "max_free_electron_transfer_ev": kin["max_elastic_electron_transfer_ev"],
            "energy_threshold_desc": "Conservative: 20.0 MeV_ee slow-track trigger, gap-free Birks-quenched nuclear recoils only (q_H=0.12, q_C=0.04)",
            **juno_tr,
            **_branch_a_portal_fields(juno_cons_eps_a),
            "eps_min_branch_b_ak": juno_cons_eps_b,
            "falsification_status": "ACTIVE_FALSIFIER_5YR_CONSERVATIVE_BRANCH_A",
        },
        {
            "id": "lz_xenonnt_inner_tpc",
            "name": "LZ / XENONnT Inner LXe TPC",
            "material": "lxe",
            "mean_chord_cm": 100.0,
            "transit_time_us": (100.0 / v_cms) * 1.0e6,
            "energy_threshold_desc": "10 keV_ee (~300 S2 e-) multi-scatter track",
            **tpc_tr,
            **_branch_a_portal_fields(None),  # Flux-limited (< 2.3 transits in 5 yr)!
            "eps_min_branch_b_ak": None,
            "Z1_energy_only_branch_a": tpc_eps_a_energy,
            "eps_energy_only_branch_a": tpc_eps_a_energy,
            "eps_energy_only_branch_b_ak": tpc_eps_b_energy,
            "falsification_status": "FLUX_LIMITED_IN_5YR_NEEDS_35YR_OR_XLZD",
        },
        {
            "id": "lz_gdls_outer_detector",
            "name": "LZ Gd-LS Scintillator Outer Detector (opt.)",
            "material": "ch2_scint",
            "mean_chord_cm": 100.0,
            "transit_time_us": (100.0 / v_cms) * 1.0e6,
            "energy_threshold_desc": "0.2 MeV_ee scintillator veto track (optimistic electronic + species-split nuclear)",
            **od_tr,
            **_branch_a_portal_fields(od_eps_a),
            "eps_min_branch_b_ak": od_eps_b,
            "falsification_status": "MARGINAL_5YR_CLEARS_CONVEX_BAND",
        },
        {
            "id": "lz_xenonnt_water_veto",
            "name": "LZ / XENONnT Full Outer Water Veto",
            "material": "water_cherenkov",
            "mean_chord_cm": 550.0,
            "transit_time_us": (550.0 / v_cms) * 1.0e6,
            "energy_threshold_desc": "Cherenkov requires beta > 0.75 (0 light at beta = 8.7e-4!)",
            **water_tr,
            **_branch_a_portal_fields(None),
            "eps_min_branch_b_ak": None,
            "falsification_status": "SUB_CHERENKOV_BLIND_TO_SLOW_DM",
        },
        {
            "id": "paleo_mica_classic_etch",
            "name": "Paleo-Detector: Classic Chemical-Etch Mica (100 cm^2 slab, A_proj = 50 cm^2, 500 Myr)",
            "material": "mica",
            "slab_area_cm2": 100.0,
            "mean_chord_cm": 1.0,
            "transit_time_us": (1.0 / v_cms) * 1.0e6,
            "energy_threshold_desc": "dE/dx_nuc >= 6,800 MeV/cm (2.4 GeV/(g/cm^2) etch gate)",
            **paleo_tr,
            **_branch_a_portal_fields(paleo_etch_eps_a),
            "eps_min_branch_b_ak": paleo_etch_eps_b,
            "falsification_status": "BELOW_CLASSIC_ETCH_THRESHOLD_FOR_Z1_LE_0p1",
        },
        {
            "id": "paleo_nano_recoil_chain",
            "name": "Paleo-Detector: Modern Nano-Track Mica/Halite (100 cm^2 slab, A_proj = 50 cm^2, 500 Myr)",
            "material": "mica",
            "slab_area_cm2": 100.0,
            "mean_chord_cm": 1.0,
            "transit_time_us": (1.0 / v_cms) * 1.0e6,
            "energy_threshold_desc": "dE/dx_nuc >= 0.1 MeV/cm (>= 10 keV-scale recoils/mm)",
            **paleo_tr,
            **_branch_a_portal_fields(paleo_nano_eps_a),
            "eps_min_branch_b_ak": paleo_nano_eps_b,
            "falsification_status": "ACTIVE_FALSIFIER_BRANCH_A_ONLY",
        },
        {
            "id": "windchime_1m3",
            "name": "Windchime-Class 1 m^3 Accelerometer Array (eps = 0 Pure Gravity)",
            "material": "pure_gravity",
            "mean_chord_cm": 66.7,
            "transit_time_us": (66.7 / v_cms) * 1.0e6,
            "energy_threshold_desc": "Pure gravity delta_v = 2GM/(bv) at b = 1 cm (zero coupling needed!)",
            **wc_tr,
            **_branch_a_portal_fields(0.0),
            "eps_min_branch_b_ak": 0.0,
            "cube_side_m_for_90cl_5yr": wc_cube_side_for_90cl_5yr_m,
            "gravitational_impulse_b1cm_range": [wc_impulse_lo, wc_impulse_mid, wc_impulse_hi],
            "falsification_status": "FLUX_LIMITED_AT_1M3_NEEDS_3M_CUBE_AND_SUB_SQL_ARRAY",
        },
    ]

    return {
        "kinematics": kin,
        "stopping_power_grid": sweep_stopping_power_grid(v_kms=v_mean_kms),
        "detectors": detectors,
        "by_id": {d["id"]: d for d in detectors},
        "windchime_impulse_b1cm": {
            "at_M_min": wc_impulse_lo,
            "at_M_mid": wc_impulse_mid,
            "at_M_max": wc_impulse_hi,
            "cube_side_m_for_90cl_5yr": wc_cube_side_for_90cl_5yr_m,
        },
    }
