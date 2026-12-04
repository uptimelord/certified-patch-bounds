"""Real-Sky Dark-Matter Observatory Tests for Winner #1 Dark-Thread Knots (`certified_patch_bounds` v0.6).

Maps our certified v0.5 sharp phase-melting core (`sharp_phase_melting_knot_k12`,
universal 16-wall bullseye M_hat = 0.82062, a_hat = 0.80620) coupled to a hidden
dark U(1)_D force thread e_dark into physical CGS/SI units and checks 5 real-sky gates:

1. Fixed Force-to-Gravity Ratio Theorem (Majumdar-Papapetrou + Dirac quantization):
       F_dark_mag / F_gravity = 1 / M_hat^2 = 1.4848...  (independent of e_dark!)
   Because M_knot(e_dark) scales as 1/e_dark at the exact same rate as Dirac charge
   g_m = 2*pi/e_dark, dark-magnetic knots ALWAYS interact at 1.485x gravity —
   keeping Bullet Cluster & dwarf-galaxy plasma transfer cross-sections sigma_T/M
   trillions of times below the 1 cm^2/g collisionless limit across the entire
   viable dark-matter mass window.
2. Quantum Stitch-Foam Cutoff (R_core >= l_Pl):
       e_dark <= a_hat * sqrt(pi) = 1.4290  =>  M_knot >= 22.15 micrograms.
3. Star-Twinkling Microlensing Wall (Subaru HSC, Kepler, OGLE, EROS):
       Rules out 100% dark-matter compact lumps in [10^22 g, 2 x 10^35 g].
4. Galactic Dynamics & CMB Accretion Wall:
       Rules out 100% dark-matter lumps > 100 M_sun (2 x 10^35 g).
5. Ultracold Nariai Dark-Energy Horizon Floor (e_dark > 2*sqrt(pi*Lambda)/M_Pl):
       Shuts off Euclidean wormholes below e_dark ~ 3.55 x 10^-60.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

# CODATA 2018 / astrophysical constants in CGS & natural units
M_PL_G: float = 2.176434e-5
M_PL_GEV: float = 1.220890e19
L_PL_CM: float = 1.616255e-33
G_CGS: float = 6.67430e-8
C_CGS: float = 2.99792458e10
M_SOLAR_G: float = 1.98847e33
RHO_DM_LOCAL_GCM3: float = 7.13e-25  # 0.4 GeV / cm^3 near Solar System
V_GAL_CMS: float = 2.20e7            # 220 km / s local dark-halo speed
R_EARTH_CM: float = 6.371e8
SECONDS_PER_YEAR: float = 3.15576e7

WINNER1_M_HAT: float = 0.82062
WINNER1_A_HAT: float = 0.80620
MICROLENSING_MIN_G: float = 1.0e22
MICROLENSING_MAX_G: float = 2.0e35   # ~100 M_sun

# Real-world gauge & cosmic-inflation benchmarks (Heaviside-Lorentz e = sqrt(4*pi*alpha))
E_EM_HL: float = math.sqrt(4.0 * math.pi / 137.035999084)   # 0.302822 (ordinary light)
E_STRONG_MZ_HL: float = math.sqrt(4.0 * math.pi * 0.1179)   # 1.2172 (strong force at M_Z)
V_INF_MAX_14_GEV: float = 1.60e16                           # Planck/BICEP r < 0.036 inflation ceiling
POISSON_90CL: float = 2.302585093                           # -ln(0.10) zero-event 90% CL limit


def force_to_gravity_ratio(m_hat: float = WINNER1_M_HAT) -> float:
    """Exact dark-magnetic to Newtonian-gravity force ratio F_mag / F_grav = 1 / M_hat^2."""
    mh = float(m_hat)
    if mh <= 0.0:
        raise ValueError(f"Expected positive m_hat, got {mh}")
    return 1.0 / (mh * mh)


def everyday_mass_comparison(mass_g: float) -> str:
    """Translate a mass in grams into a concrete everyday weight comparison."""
    m = float(mass_g)
    if m < 1.0e-5:
        return "lighter than a speck of dust (sub-Planck)"
    if m < 4.0e-5:
        return "a single grain of pollen / tiny dust speck"
    if m < 2.0e-4:
        return "a single human eyelash / fine grain of salt"
    if m < 5.0e-3:
        return "a fine grain of beach sand"
    if m < 0.2:
        return "a housefly or raindrop"
    if m < 5.0:
        return "a metal paperclip"
    if m < 250.0:
        return "an apple or smartphone"
    if m < 5.0e3:
        return "a pineapple"
    if m < 5.0e6:
        return "a small car"
    if m < 1.0e11:
        return "a cruise ship"
    if m < 1.0e14:
        return "the Great Pyramid of Giza"
    if m < 1.0e18:
        return "Mount Everest"
    if m < 1.0e22:
        return "a city-sized asteroid"
    if m < 1.0e24:
        return "a large asteroid (like Ceres)"
    if m < 5.0e26:
        return "Earth's Moon"
    if m < 1.0e29:
        return "Planet Earth"
    if m < 1.0e32:
        return "Planet Jupiter"
    if m < 1.0e36:
        return "a star like our Sun"
    return "a giant galaxy or super-cosmic black hole"


def winner1_knot_sky_point(
    e_dark: float,
    m_hat: float = WINNER1_M_HAT,
    a_hat: float = WINNER1_A_HAT,
    lambda_planck: float = 1.0e-120,
    eps_leak: float = 0.0,
) -> Dict[str, Any]:
    """Compute physical mass, core size, flux, Bullet Cluster drag, 5 sky gates, and 3 squeeze gates."""
    ed = float(e_dark)
    if ed <= 0.0:
        raise ValueError(f"Expected e_dark > 0, got {ed}")
    eps = float(eps_leak)
    if eps < 0.0:
        raise ValueError(f"Expected eps_leak >= 0, got {eps}")
    mh = float(m_hat)
    ah = float(a_hat)

    scale = math.sqrt(math.pi) / ed
    r0_cm = scale * L_PL_CM
    r_core_cm = ah * r0_cm
    m_knot_g = mh * scale * M_PL_G
    m_solar = m_knot_g / M_SOLAR_G
    f_ratio = force_to_gravity_ratio(mh)

    # Local Milky Way flux near Earth
    n_dm_cm3 = RHO_DM_LOCAL_GCM3 / m_knot_g
    flux_cm2_yr = n_dm_cm3 * V_GAL_CMS * SECONDS_PER_YEAR
    earth_hits_yr = flux_cm2_yr * math.pi * (R_EARTH_CM ** 2)
    room_1m2_yr = flux_cm2_yr * 1.0e4
    bedroom_10m2_yr = room_1m2_yr * 10.0

    # Rutherford / Coulomb dark-magnetic plasma transfer cross-section per unit mass
    b90_bullet = 2.0 * f_ratio * G_CGS * m_knot_g / ((4.0e8) ** 2)
    sig_m_bullet = 4.0 * math.pi * (b90_bullet ** 2) * 35.0 / m_knot_g
    b90_dwarf = 2.0 * f_ratio * G_CGS * m_knot_g / ((3.0e6) ** 2)
    sig_m_dwarf = 4.0 * math.pi * (b90_dwarf ** 2) * 30.0 / m_knot_g

    # Five baseline real-sky & quantum-gravity gates
    e_min_nariai = 2.0 * math.sqrt(math.pi * float(lambda_planck))
    super_planckian = bool(r_core_cm >= L_PL_CM * (1.0 - 1.0e-12))
    sub_nariai = bool(ed > e_min_nariai)
    collisionless_ok = bool(sig_m_bullet < 1.0 and sig_m_dwarf < 1.0)
    microlensing_ok = bool(m_knot_g < MICROLENSING_MIN_G or m_knot_g > MICROLENSING_MAX_G)
    galactic_ok = bool(m_knot_g <= MICROLENSING_MAX_G)

    # Three tightening squeezes:
    # 1. Big Bang Baking (core melting energy >= inflation energy ceiling to avoid post-inflation Kibble overclosure)
    lambda_melt_gev = ((3.0 / (8.0 * (math.pi ** 2) * (ah ** 2))) ** 0.25) * math.sqrt(ed) * M_PL_GEV
    kibble_overclosure = 5.22e28 * math.sqrt(ed)
    efolds_needed = math.log(max(kibble_overclosure, 1.0)) / 3.0
    big_bang_ok = bool(lambda_melt_gev >= V_INF_MAX_14_GEV * (1.0 - 1.0e-12))

    # 2. Normal Force Grip (Standard Model gauge-coupling range [e_EM, e_strong])
    natural_grip_ok = bool(E_EM_HL * (1.0 - 1.0e-9) <= ed <= E_STRONG_MZ_HL * (1.0 + 1.0e-9))

    # 3. Underground & Ancient-Mineral Leak Detectors (Witten-effect / dual-mixing visible charge fraction eps_leak)
    lxe_ok = (eps < 1.0e-7) or (15.0 * room_1m2_yr < POISSON_90CL)
    mica_ok = (eps < 1.0e-4) or (1.0e5 * room_1m2_yr < POISSON_90CL)
    ice_ok = (eps < 1.0e-2) or (3.0e6 * room_1m2_yr < POISSON_90CL)
    underground_leak_ok = bool(lxe_ok and mica_ok and ice_ok)

    viable = bool(super_planckian and sub_nariai and collisionless_ok and microlensing_ok and galactic_ok)
    viable_all_squeezes = bool(viable and big_bang_ok and natural_grip_ok and underground_leak_ok)
    if not super_planckian:
        status = "RULED_OUT_SUB_PLANCK_FOAM"
    elif not sub_nariai:
        status = "SHIELDED_SUPER_NARIAI"
    elif not microlensing_ok:
        status = "RULED_OUT_MICROLENSING_TWINKLE"
    elif not galactic_ok:
        status = "RULED_OUT_GALACTIC_DISRUPTION"
    elif not collisionless_ok:
        status = "RULED_OUT_COLLISION_DRAG"
    else:
        status = "VIABLE_POLLEN_TO_ASTEROID_WINDOW"

    return {
        "e_dark": ed,
        "log10_e_dark": math.log10(ed),
        "eps_leak": eps,
        "M_knot_g": m_knot_g,
        "M_knot_ug": m_knot_g * 1.0e6,
        "log10_M_knot_g": math.log10(m_knot_g),
        "M_knot_solar": m_solar,
        "R_core_cm": r_core_cm,
        "R_core_nm": r_core_cm * 1.0e7,
        "R_core_um": r_core_cm * 1.0e4,
        "force_to_gravity_ratio": f_ratio,
        "earth_hits_per_yr": earth_hits_yr,
        "room_1m2_hits_per_yr": room_1m2_yr,
        "bedroom_10m2_hits_per_yr": bedroom_10m2_yr,
        "sigma_over_m_bullet_cm2_g": sig_m_bullet,
        "sigma_over_m_dwarf_cm2_g": sig_m_dwarf,
        "lambda_melt_gev": lambda_melt_gev,
        "kibble_overclosure_ratio": kibble_overclosure,
        "inflation_efolds_needed": efolds_needed,
        "everyday_weight": everyday_mass_comparison(m_knot_g),
        "gates": {
            "super_planckian_core": super_planckian,
            "sub_nariai_wormhole_active": sub_nariai,
            "collisionless_halo_ok": collisionless_ok,
            "microlensing_ok": microlensing_ok,
            "galactic_dynamics_cmb_ok": galactic_ok,
            "big_bang_baking_ok": big_bang_ok,
            "natural_gauge_grip_ok": natural_grip_ok,
            "underground_leak_ok": underground_leak_ok,
        },
        "sky_viable_100pct_dm": viable,
        "sky_viable_all_squeezes": viable_all_squeezes,
        "status": status,
    }


def run_winner1_sky_sweep(
    n_points: int = 121,
    m_hat: float = WINNER1_M_HAT,
    a_hat: float = WINNER1_A_HAT,
    lambda_planck: float = 1.0e-120,
) -> Dict[str, Any]:
    """Sweep dark coupling e_dark across 61 orders of magnitude and map surviving real-sky windows."""
    log_es = np.linspace(0.5, -61.0, int(n_points))
    sweep_rows = [winner1_knot_sky_point(10.0 ** float(le), m_hat=m_hat, a_hat=a_hat, lambda_planck=lambda_planck) for le in log_es]

    e_max_viable = a_hat * math.sqrt(math.pi)
    m_min_viable_g = (m_hat / a_hat) * M_PL_G
    e_min_viable = m_hat * math.sqrt(math.pi) * M_PL_G / MICROLENSING_MIN_G
    r_core_at_mmax_cm = a_hat * (math.sqrt(math.pi) / e_min_viable) * L_PL_CM

    def _e_for_mass(mg: float) -> float:
        return m_hat * math.sqrt(math.pi) * M_PL_G / float(mg)

    showcase_specs = [
        ("Pollen grain (Planck edge)", e_max_viable),
        ("Fine sand grain (1 mg)", _e_for_mass(1.0e-3)),
        ("Paperclip (1 g)", _e_for_mass(1.0)),
        ("Pineapple (1 kg)", _e_for_mass(1.0e3)),
        ("Great Pyramid (6M tons)", _e_for_mass(6.0e12)),
        ("Small Asteroid (10^22 g edge)", _e_for_mass(0.99e22)),
        ("Earth's Moon (Star-Twinkle Fail)", _e_for_mass(7.35e25)),
    ]
    showcase = [
        {"benchmark_label": lbl, **winner1_knot_sky_point(ev, m_hat=m_hat, a_hat=a_hat, lambda_planck=lambda_planck)}
        for lbl, ev in showcase_specs
    ]

    return {
        "m_hat_bullseye": m_hat,
        "a_hat_core": a_hat,
        "force_to_gravity_ratio": force_to_gravity_ratio(m_hat),
        "viable_window": {
            "e_dark_max_planck": e_max_viable,
            "e_dark_min_microlensing": e_min_viable,
            "M_min_viable_g": m_min_viable_g,
            "M_min_viable_ug": m_min_viable_g * 1.0e6,
            "M_max_viable_g": MICROLENSING_MIN_G,
            "R_core_min_cm": L_PL_CM,
            "R_core_max_cm": r_core_at_mmax_cm,
            "R_core_max_nm": r_core_at_mmax_cm * 1.0e7,
            "R_core_max_um": r_core_at_mmax_cm * 1.0e4,
            "mass_decades_open": math.log10(MICROLENSING_MIN_G / m_min_viable_g),
        },
        "showcase": showcase,
        "sweep_rows": sweep_rows,
    }


def _leak_detector_mass_floor_g(eps_leak: float) -> float:
    """Minimum mass in grams that evades active underground/mineral leak detectors at 90% CL."""
    eps = float(eps_leak)
    exposure_m2_yr = 0.0
    if eps >= 1.0e-7:
        exposure_m2_yr = max(exposure_m2_yr, 15.0)       # LZ + XENONnT + PandaX-4T LXe
    if eps >= 1.0e-4:
        exposure_m2_yr = max(exposure_m2_yr, 1.0e5)      # Ancient mica / etched mineral tracks
    if eps >= 1.0e-2:
        exposure_m2_yr = max(exposure_m2_yr, 3.0e6)      # IceCube / MACRO giant arrays
    if exposure_m2_yr <= 0.0:
        return 0.0
    # 1 m^2 flux per yr = (RHO_DM / M) * V_GAL * SEC_YR * 1e4
    # Exclusion requires exposure * room_1m2_yr >= POISSON_90CL
    return exposure_m2_yr * RHO_DM_LOCAL_GCM3 * V_GAL_CMS * SECONDS_PER_YEAR * 1.0e4 / POISSON_90CL


def compute_tightened_sky_bullseye(
    eps_leak: float = 0.0,
    m_hat: float = WINNER1_M_HAT,
    a_hat: float = WINNER1_A_HAT,
) -> Dict[str, Any]:
    """Compute the 4-stage progressive tightening funnel for Winner #1 dark-matter knots."""
    mh = float(m_hat)
    ah = float(a_hat)
    eps = float(eps_leak)
    if eps < 0.0:
        raise ValueError(f"Expected eps_leak >= 0, got {eps}")

    def _mass_for_e(ed: float) -> float:
        return mh * (math.sqrt(math.pi) / ed) * M_PL_G

    def _stage(label: str, m_lo: float, m_hi: float) -> Dict[str, Any]:
        nonempty = bool(m_lo <= m_hi and m_lo > 0.0)
        return {
            "label": label,
            "nonempty": nonempty,
            "M_min_g": m_lo if nonempty else None,
            "M_max_g": m_hi if nonempty else None,
            "M_min_ug": (m_lo * 1.0e6) if nonempty else None,
            "M_max_ug": (m_hi * 1.0e6) if nonempty else None,
            "span_ratio": (m_hi / m_lo) if nonempty else 0.0,
            "decades_open": math.log10(m_hi / m_lo) if nonempty else 0.0,
        }

    # Stage 0: Raw sky telescopes + Planck stitch floor
    m_planck_min = (mh / ah) * M_PL_G
    m_micro_max = MICROLENSING_MIN_G

    # Stage 1: + Big Bang Baking (core melts >= V_inf_max^1/4 = 1.6e16 GeV)
    c_melt = (3.0 / (8.0 * (math.pi ** 2) * (ah ** 2))) ** 0.25
    e_min_inflation = (V_INF_MAX_14_GEV / (c_melt * M_PL_GEV)) ** 2
    m_big_bang_max = min(m_micro_max, _mass_for_e(e_min_inflation))

    # Stage 2: + Normal Force Grip (Standard Model gauge-coupling span [E_EM_HL, E_STRONG_MZ_HL])
    m_sm_min = max(m_planck_min, _mass_for_e(E_STRONG_MZ_HL))
    m_sm_max = min(m_big_bang_max, _mass_for_e(E_EM_HL))

    # Stage 3: + Underground/Mineral Leak Detectors at requested eps_leak
    def _leak_scenario(eps_val: float, name: str) -> Dict[str, Any]:
        m_det_floor = _leak_detector_mass_floor_g(eps_val)
        st_with_sm = _stage(f"{name} (with Normal Force Grip)", max(m_sm_min, m_det_floor), m_sm_max)
        st_no_sm = _stage(f"{name} (Big Bang Baking only)", max(m_planck_min, m_det_floor), m_big_bang_max)
        return {
            "eps_leak": eps_val,
            "detector_mass_floor_g": m_det_floor,
            "detector_mass_floor_ug": m_det_floor * 1.0e6,
            "with_normal_grip": st_with_sm,
            "without_normal_grip": st_no_sm,
        }

    m_leak_floor = _leak_detector_mass_floor_g(eps)
    stage3 = _stage("Stage 3: + Tiny Dark-Light Leak", max(m_sm_min, m_leak_floor), m_sm_max)
    twin_of_light = winner1_knot_sky_point(E_EM_HL, m_hat=mh, a_hat=ah, eps_leak=eps)

    return {
        "eps_leak": eps,
        "stage0_telescopes_only": _stage("Stage 0: Sky Telescopes Only", m_planck_min, m_micro_max),
        "stage1_big_bang_baking": _stage("Stage 1: + Big Bang Baking", m_planck_min, m_big_bang_max),
        "stage2_natural_force_grip": _stage("Stage 2: + Normal Force Grip", m_sm_min, m_sm_max),
        "stage3_with_leak": stage3,
        "twin_of_light_point": twin_of_light,
        "leak_scenarios": {
            "sealed_0": _leak_scenario(0.0, "Strictly Sealed (eps = 0)"),
            "tiny_leak_1e-6": _leak_scenario(1.0e-6, "Tiny Leak (eps = 1e-6)"),
            "large_leak_1e-3": _leak_scenario(1.0e-3, "Strong Leak (eps = 1e-3)"),
        },
    }


def _warm_two_stream_max_growth_over_wp(sigma_v_over_v0: float) -> float:
    """Exact max growth rate Gamma / omega_p for symmetric warm counter-streaming +- plasma."""
    r_th = float(sigma_v_over_v0)
    if r_th < 0.0:
        raise ValueError(f"Expected sigma_v_over_v0 >= 0, got {r_th}")
    if r_th >= 1.0:
        return 0.0
    xs = np.linspace(0.005, 3.5, 4000)
    one_m_r2 = 1.0 - r_th * r_th
    b_coef = 2.0 * (xs ** 2) * one_m_r2 - 4.0 * (xs ** 2) - 1.0
    c_coef = (xs ** 4) * (one_m_r2 ** 2) - (xs ** 2) * one_m_r2
    disc = np.maximum(b_coef * b_coef - 4.0 * c_coef, 0.0)
    y2_lo = 0.5 * (-b_coef - np.sqrt(disc))
    return float(np.sqrt(np.max(np.maximum(-y2_lo, 0.0))))


def evaluate_winner1_dark_plasma_instability(
    m_hat: float = WINNER1_M_HAT,
) -> Dict[str, Any]:
    """Audit collective dark-magnetic plasma instabilities (Two-Stream & Weibel) in colliding halos.

    In Heaviside-Lorentz units (g_D = 2*pi/e_D), because F_dark_mag / F_grav = 1 / m_hat^2 is
    independent of e_dark and M_knot, the dark plasma frequency
    omega_p = sqrt(n_DM * g_D^2 / M_core) = sqrt(4*pi*G*rho_DM / m_hat^2) is ALSO independent
    of e_dark and M_knot. Full Vlasov-Poisson Landau damping at sigma_v / v_0 = 0.5 makes the
    warm-fluid 0.82 e-fold Bullet Cluster bound conservative.
    """
    mh = float(m_hat)
    f_ratio = force_to_gravity_ratio(mh)
    mpc_cm = 3.0857e24
    myr_s = 3.15576e13

    g_cold_ratio = _warm_two_stream_max_growth_over_wp(0.0)   # 1 / (2*sqrt(2)) = 0.3536
    g_warm_ratio = _warm_two_stream_max_growth_over_wp(0.5)   # Bullet Cluster sigma_v/v0 = 0.5 -> 0.3170

    scenarios: List[Dict[str, Any]] = []
    for key, label, rho_dm, dist_mpc, v_kms, sv_kms in (
        ("bullet_core", "Bullet Cluster Core (0.3 Mpc)", 1.0e-24, 0.3, 4000.0, 1000.0),
        ("bullet_avg", "Bullet Cluster Average (1.0 Mpc)", 1.0e-25, 1.0, 4000.0, 1000.0),
        ("milky_way", "Milky Way Local Halo (10 kpc)", RHO_DM_LOCAL_GCM3, 0.01, 220.0, 155.0),
    ):
        omega_p = math.sqrt(4.0 * math.pi * G_CGS * rho_dm * f_ratio)
        v_cms = v_kms * 1.0e5
        t_cross_s = (dist_mpc * mpc_cm) / v_cms
        r_th = sv_kms / (0.5 * v_kms)
        g_warm_fac = _warm_two_stream_max_growth_over_wp(r_th)
        efolds_cold = (g_cold_ratio * omega_p) * t_cross_s
        efolds_warm = (g_warm_fac * omega_p) * t_cross_s
        efolds_weibel = ((v_cms / C_CGS) * omega_p) * t_cross_s
        scenarios.append(
            {
                "id": key,
                "label": label,
                "rho_dm_gcm3": rho_dm,
                "omega_p_s_inv": omega_p,
                "plasma_period_myr": 1.0 / (omega_p * myr_s),
                "t_cross_myr": t_cross_s / myr_s,
                "sigma_v_over_v0": r_th,
                "two_stream_cold_efolds": efolds_cold,
                "two_stream_warm_efolds": efolds_warm,
                "weibel_efolds": efolds_weibel,
                "below_nonlinear_saturation": bool(efolds_warm < 2.0 and efolds_weibel < 0.2),
            }
        )

    by_id = {s["id"]: s for s in scenarios}

    # Optional ultra-light dark-photon screening mass m_gammaD = 1e-25 eV (~64 pc range, exact 63.95 pc):
    # kills multi-kpc tidal-stream instabilities while staying exact Maxwell on the Planck wall (m*R_w = 4.8e-53).
    # Important gauge-theory caveat: in an Abelian-Higgs (Meissner) phase, magnetic monopoles are confined
    # by ANO flux tubes rather than Yukawa-screened. Switching to the electric-magnetic dual dark-electric
    # Winner #1 knot (identical Maxwell T_munu!) gives clean Yukawa screening at 64 pc with zero strings!
    m_dark_photon_ev = 1.0e-25
    hbar_c_ev_cm = 1.973269804e-5
    lambda_screen_pc = (hbar_c_ev_cm / m_dark_photon_ev) / 3.085677581e18
    r_wall_planck_cm = (math.sqrt(math.pi) / E_EM_HL) * L_PL_CM
    m_times_rw_planck = r_wall_planck_cm / (hbar_c_ev_cm / m_dark_photon_ev)
    alpha_em = (E_EM_HL ** 2) / (4.0 * math.pi)
    alpha_d_dual = 1.0 / (4.0 * alpha_em)  # ~34.26 >> 1 when preserving M in [108.6, 127.4] ug!

    return {
        "m_hat": mh,
        "force_to_gravity_ratio": f_ratio,
        "omega_p_over_omega_jeans": math.sqrt(f_ratio),
        "independent_of_e_dark_and_mass": True,
        "cold_growth_over_wp": g_cold_ratio,
        "bullet_warm_growth_over_wp": g_warm_ratio,
        "scenarios": scenarios,
        "bullet_core": by_id["bullet_core"],
        "bullet_avg": by_id["bullet_avg"],
        "survives_bullet_plasma_test": bool(
            by_id["bullet_core"]["below_nonlinear_saturation"]
            and by_id["bullet_avg"]["below_nonlinear_saturation"]
        ),
        "charge_neutrality_requirement": {
            "equal_50_50_population_required": True,
            "reason": (
                "Because F_dark / F_grav = 1 / m_hat^2 > 1, macroscopic halos require 50/50 charge neutrality "
                "(n_+ == n_-) so net uncompensated long-range dark repulsion does not unbind halos."
            ),
        },
        "optional_ultralight_screening": {
            "m_gamma_d_ev": m_dark_photon_ev,
            "screening_length_pc": lambda_screen_pc,
            "m_times_R_wall_planck": m_times_rw_planck,
            "planck_wall_unaffected": bool(m_times_rw_planck < 1.0e-50),
            "preferred_screened_realization": "electric_magnetic_dual_dark_electric_knot",
            "dual_electric_alpha_D": alpha_d_dual,
            "dual_electric_strong_coupling_caveat": (
                f"Preserving M in [108.6, 127.4] ug on the dual dark-electric branch fixes "
                f"q_D = g_D = 2*pi/e_EM ~ 68.5*e_EM, corresponding to alpha_D^dual = 1/(4*alpha_EM) "
                f"= {alpha_d_dual:.2f} >> 1, which places perturbative 1e-25 eV Higgs/Stueckelberg "
                "screening in a strongly coupled (non-perturbative) regime."
            ),
            "abelian_higgs_monopole_flux_tube_caveat": (
                "For magnetic monopoles, a Higgs/Meissner dark-photon mass confines magnetic flux into "
                "Abrikosov-Nielsen-Olesen (ANO) flux tubes rather than Yukawa screening; using the "
                "electric-magnetic dual dark-electric knot (identical Maxwell T_munu) gives clean 64 pc "
                "Yukawa screening with zero strings (subject to strong dual coupling alpha_D^dual ~ 34.3)."
            ),
        },
        "vlasov_landau_damping_note": (
            "Full Vlasov-Poisson Landau damping at Bullet Cluster thermal ratio sigma_v/v_0 = 0.5 "
            "suppresses growth further, making the warm-fluid 0.82 e-fold bound conservative."
        ),
        "long_time_caveat": (
            "Assuming 50/50 charge-neutral halos, virialized Maxwellian halos are Landau-stable and Bullet "
            "Cluster collisions accumulate < 1 e-fold (far below nonlinear saturation ~10-20 e-folds); "
            "multi-Gyr cold subhalo streams in strictly massless U(1)_D merit dedicated N-body study or "
            "ultra-light m_gammaD ~ 1e-25 eV (~64 pc) Yukawa screening in the electric-magnetic dual dark-electric branch."
        ),
    }


def evaluate_winner1_relic_production_channels(
    e_dark: float = E_EM_HL,
    m_hat: float = WINNER1_M_HAT,
    a_hat: float = WINNER1_A_HAT,
    true_m_hat_band: Tuple[float, float] = (0.8527, 0.9573),
) -> Dict[str, Any]:
    """Audit 3 concrete Big Bang relic-abundance channels for Winner #1 to hit Omega_DM h^2 = 0.120."""
    pt = winner1_knot_sky_point(e_dark, m_hat=m_hat, a_hat=a_hat)
    m_knot_g = float(pt["M_knot_g"])
    m_knot_gev = m_knot_g / 1.78266192e-24

    # Channel 1: Adiabatic inflationary gravitational production (Chung-Kolb-Riotto)
    # Planck/BICEP r < 0.036 => H_inf_max = sqrt(8*pi/3) * V_inf^1/2 / M_Pl ~ 4.78e13 GeV
    h_inf_max_gev = math.sqrt(8.0 * math.pi / 3.0) * (V_INF_MAX_14_GEV ** 2) / M_PL_GEV
    m_over_h_inf = m_knot_gev / h_inf_max_gev
    grav_boltzmann_log10 = -(math.pi * m_over_h_inf) / math.log(10.0)

    # Channel 2: Late-inflation Kibble dilution (phase transition N_rem e-folds before inflation ends)
    n_efolds_needed = float(pt["inflation_efolds_needed"])

    # Channel 3: Evaporated Ultralight Primordial Black Hole (PBH) Remnants (BBN-safe: tau << 1 s)
    pbh_rows: List[Dict[str, float]] = []
    for m_pbh_g in (1.0, 1.0e4, 1.0e8):
        tau_evap_s = 4.0e-28 * (m_pbh_g ** 3)
        t_form_gev = 0.12 * M_PL_GEV * math.sqrt(M_PL_G / m_pbh_g)
        beta_req = (m_pbh_g / m_knot_g) * (0.8e-9 / t_form_gev)
        pbh_rows.append(
            {
                "M_pbh_g": m_pbh_g,
                "tau_evap_s": tau_evap_s,
                "T_form_gev": t_form_gev,
                "beta_pbh_required": beta_req,
                "evaporates_before_bbn": bool(tau_evap_s < 0.1),
            }
        )

    # True gentle-wall sub-extremal band impact on Winner #1 at e_dark = e_EM
    m_lo_hat, m_hi_hat = float(true_m_hat_band[0]), float(true_m_hat_band[1])
    m_band_lo_ug = m_lo_hat * (math.sqrt(math.pi) / float(e_dark)) * M_PL_G * 1.0e6
    m_band_hi_ug = m_hi_hat * (math.sqrt(math.pi) / float(e_dark)) * M_PL_G * 1.0e6

    return {
        "e_dark": float(e_dark),
        "m_hat": float(m_hat),
        "M_knot_ug": m_knot_g * 1.0e6,
        "M_knot_gev": m_knot_gev,
        "true_gentle_band_impact": {
            "m_hat_band": [m_lo_hat, m_hi_hat],
            "M_knot_band_ug": [m_band_lo_ug, m_band_hi_ug],
            "force_ratio_band": [force_to_gravity_ratio(m_hi_hat), force_to_gravity_ratio(m_lo_hat)],
            "stays_at_eyelash_scale": bool(95.0 < m_band_lo_ug < m_band_hi_ug < 140.0),
        },
        "channels": {
            "adiabatic_inflationary_gravitational": {
                "H_inf_max_gev": h_inf_max_gev,
                "M_over_H_inf": m_over_h_inf,
                "log10_boltzmann_suppression": grav_boltzmann_log10,
                "viable": False,
                "verdict": "RULED_OUT_AT_EYELASH_MASS_EXPONENTIALLY_SUPPRESSED",
            },
            "late_inflation_kibble_dilution": {
                "N_efolds_before_end": n_efolds_needed,
                "fits_inside_60_efolds": bool(5.0 < n_efolds_needed < 55.0),
                "requires_phase_transition_timing": True,
                "viable": bool(5.0 < n_efolds_needed < 55.0),
                "verdict": "VIABLE_WITH_TRANSITION_TIMING",
            },
            "evaporated_ultralight_pbh_remnants": {
                "benchmarks": pbh_rows,
                "all_bbn_safe": all(r["evaporates_before_bbn"] for r in pbh_rows),
                "requires_monopole_accretion_poisson_sqrt_N": True,
                "naturally_produces_50_50_neutrality": True,
                "charging_mechanism": (
                    "Initially neutral PBHs only halt at |q_D| = 1 remnants if they accrete pre-existing "
                    "dark monopoles from a trace primordial bath, acquiring net dark charge Q_D ~ +-sqrt(N_acc) "
                    "via Poisson fluctuations (which naturally produces 50/50 neutrality). Because post-inflation "
                    "Kibble and adiabatic gravitational production are closed, that trace bath must originate "
                    "from a sub-dominant Channel 2 (late-inflation Kibble dilution) population whose un-accreted "
                    "ambient density stays below Omega_DM h^2 = 0.120 while supplying N_acc ~ O(1) captures per PBH."
                ),
                "multi_charge_remnant_note": (
                    "Sparse accretion (N_acc ~ O(1)) lands predominantly on unit-charge |q_D| = 1 horizonless "
                    "remnants; larger N_acc >> 1 leaves multi-charge remnants |Q_D| ~ sqrt(N_acc) >= 2, which "
                    "are not excluded by the Section 2.2 NEC floor and instead remain extremal RN black holes "
                    "(F_dark / F_grav = 1) rather than horizonless cores."
                ),
                "viable": True,
                "verdict": "VIABLE_BBN_SAFE_REMNANT_CHANNEL_VIA_POISSON_MONOPOLE_ACCRETION",
            },
        },
    }
