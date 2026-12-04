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
from typing import Any, Dict, List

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
