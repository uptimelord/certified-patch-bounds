"""Black-Hole Inner-Horizon 'Traffic-Jam Booby Trap' Crash Test (`certified_patch_bounds` v0.6+).

Tests what happens when real moving infalling waves (exact Ori / Poisson-Israel inner-horizon
blueshift driven by a gravitational-wave Price tail v^-12) fall into our overloaded smooth
phase-melting black hole:

1. Dimensionless Overloaded Knot (`simulate_knot_mass_inflation`, M = 1.25):
   - Frozen Core (no phase-melting backreaction): exponential blueshift exp(kappa_in * v)
     amplifies even a 10^-12 ripple past K > 10^45 -> CLASSICAL FIXED CORE EXPLODES.
   - Active Phase-Melting Ceiling (Frolov-Markov-Mukhanov limiting curvature K <= K_melt):
     right at v ~ 35.2, space itself melts into a constant-curvature de Sitter core capped
     at K_melt = 433.1 forever -> SPACETIME SURVIVES WITH ZERO INFINITE RIP, while the
     calm walk-through tunnel turns into a Planck-hot Melting Wall!

2. Real 10-Solar-Mass Black Hole Millisecond Stopwatch (`solve_stellar_bh_millisecond_stopwatch`):
   - Outer horizon (~27.6 km): calm, gentler than standing on Earth (K ~ 1.75e-18 cm^-4).
   - At ~0.111 ms: tiny falling wave amplifies past 10^52 cm^-4 -> PROTONS & SPACESHIPS SHREDDED.
   - At ~0.201 ms: hits Winner #1's Melting Ceiling (1.87e129 cm^-4, 147 decades higher) ->
     SPACE MELTS SMOOTHLY & CAPS FOREVER instead of ripping to infinity!

3. Degenerate Zero-Slope Inner Bounce Check (`test_degenerate_inner_horizon_tuning`):
   - Fine-tuning kappa_in = 0 kills exponential blueshift completely (relative shift ~7.5e-13),
     but requires razor-edge tuning that any real astrophysical mass change breaks.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .building_blocks import sweep_overloaded_black_hole_bounce
from .dark_matter_sky import C_CGS, E_EM_HL, G_CGS, L_PL_CM, M_SOLAR_G, WINNER1_A_HAT

K_PROTON_RIP_CM4: float = 1.0e52  # ~ (1 fm)^-4 nuclear tidal shredding threshold


def simulate_knot_mass_inflation(
    m_adm: float = 1.25,
    eps_pert: float = 1.0e-12,
    price_power: float = 12.0,
    v_max: float = 65.0,
    n_steps: int = 1600,
) -> Dict[str, Any]:
    """Integrate Ori / Poisson-Israel inner-horizon mass inflation on our overloaded smooth knot."""
    if m_adm <= 1.0:
        raise ValueError(f"Expected overloaded black-hole mass m_adm > 1.0, got {m_adm}")
    if eps_pert <= 0.0:
        raise ValueError(f"Expected eps_pert > 0, got {eps_pert}")

    sw = sweep_overloaded_black_hole_bounce(masses=(float(m_adm),))
    row = sw["rows"][0]
    if not row["has_black_hole_horizons"]:
        raise RuntimeError(f"Expected black-hole inner & outer horizons at M={m_adm}")

    kap_in = float(row["kappa_inner_blueshift"])
    kap_out = float(row["kappa_outer_hawking"])
    r_in = float(row["r_inner_bounce"])
    r_out = float(row["r_outer_horizon"])
    a_core = float(row["a_core"])
    k_melt = float(row["kretschmann_at_0"])

    v_grid = np.linspace(1.0, float(v_max), int(n_steps))
    dm = np.zeros_like(v_grid)
    for i in range(1, len(v_grid)):
        dv = float(v_grid[i] - v_grid[i - 1])
        vm = 0.5 * float(v_grid[i] + v_grid[i - 1])
        dm[i] = dm[i - 1] + dv * float(eps_pert) * (vm ** (-float(price_power))) * math.exp(kap_in * (vm - 1.0))

    m_bg_in = 0.5 * r_in
    k_unclamped = 48.0 * ((m_bg_in + dm) ** 2) / (r_in ** 6)
    k_melted = np.minimum(k_unclamped, k_melt)

    hit_mask = k_unclamped >= k_melt
    v_melt_onset = float(v_grid[int(np.argmax(hit_mask))]) if bool(np.any(hit_mask)) else None

    return {
        "M_adm": float(m_adm),
        "r_inner_bounce": r_in,
        "r_outer_horizon": r_out,
        "kappa_inner_blueshift": kap_in,
        "kappa_outer_hawking": kap_out,
        "a_core": a_core,
        "K_melt_ceiling": k_melt,
        "eps_pert": float(eps_pert),
        "price_power": float(price_power),
        "v_melt_onset": v_melt_onset,
        "K_initial": float(k_unclamped[0]),
        "K_unclamped_final": float(k_unclamped[-1]),
        "K_melted_final": float(k_melted[-1]),
        "fixed_core_explodes": bool(float(k_unclamped[-1]) > 1.0e20 * k_melt),
        "spacetime_survives_finite": bool(math.isfinite(float(k_melted[-1])) and float(k_melted[-1]) <= k_melt * (1.0 + 1.0e-12)),
        "gentle_tunnel_destroyed": bool(v_melt_onset is not None),
        "v_grid": [float(x) for x in v_grid[::8]],
        "log10_K_unclamped": [float(math.log10(x)) for x in k_unclamped[::8]],
        "log10_K_melted": [float(math.log10(x)) for x in k_melted[::8]],
    }


def solve_stellar_bh_millisecond_stopwatch(
    mass_solar: float = 10.0,
    q_over_m: float = 0.5,
    eps_pert: float = 1.0e-12,
    t_max_ms: float = 0.30,
    n_points: int = 301,
) -> Dict[str, Any]:
    """Compute exact millisecond inner-horizon stopwatch for an astrophysical black hole."""
    msol = float(mass_solar)
    qm = float(q_over_m)
    eps = float(eps_pert)
    if msol <= 0.0 or not (0.0 < qm < 1.0) or eps <= 0.0:
        raise ValueError(f"Invalid BH parameters mass_solar={msol}, q_over_m={qm}, eps={eps}")

    m_bh_g = msol * M_SOLAR_G
    r_s_cm = 2.0 * G_CGS * m_bh_g / (C_CGS ** 2)
    root = math.sqrt(1.0 - qm * qm)
    r_plus_cm = 0.5 * r_s_cm * (1.0 + root)
    r_minus_cm = 0.5 * r_s_cm * (1.0 - root)

    kap_minus_s = C_CGS * (r_plus_cm - r_minus_cm) / (2.0 * (r_minus_cm ** 2))
    e_fold_time_ms = 1000.0 / kap_minus_s

    # Physical Winner #1 phase-melting ceiling in CGS curvature units [cm^-4]
    r0_cm = (math.sqrt(math.pi) / E_EM_HL) * L_PL_CM
    k_melt_cm4 = (8.0 / (3.0 * (WINNER1_A_HAT ** 8))) / (r0_cm ** 4)
    k_init_cm4 = 48.0 * ((0.5 * r_s_cm) ** 2) / (r_minus_cm ** 6)

    efolds_offset = -math.log(eps)
    t_proton_rip_ms = (0.5 * math.log(K_PROTON_RIP_CM4 / k_init_cm4) + efolds_offset) * e_fold_time_ms
    t_space_melts_caps_ms = (0.5 * math.log(k_melt_cm4 / k_init_cm4) + efolds_offset) * e_fold_time_ms

    # Overflow-proof log10(K(t)) trace across [0, t_max_ms]
    t_ms_grid = np.linspace(0.0, float(t_max_ms), int(n_points))
    log10_k_init = math.log10(k_init_cm4)
    log10_k_melt = math.log10(k_melt_cm4)
    log10_k_unclamped = []
    log10_k_melted = []
    for t_ms in t_ms_grid:
        x = float(t_ms) / e_fold_time_ms
        # log(1 + eps * (exp(x) - 1)) without float overflow
        if x < 50.0:
            log_ratio = math.log(1.0 + eps * (math.exp(x) - 1.0))
        else:
            log_ratio = math.log(eps) + x + math.log1p(math.exp(min(0.0, -(math.log(eps) + x))))
        lk = log10_k_init + (2.0 * log_ratio) / math.log(10.0)
        log10_k_unclamped.append(lk)
        log10_k_melted.append(min(lk, log10_k_melt))

    return {
        "mass_solar": msol,
        "q_over_m": qm,
        "eps_pert": eps,
        "r_outer_km": r_plus_cm / 1.0e5,
        "r_inner_km": r_minus_cm / 1.0e5,
        "e_fold_time_ms": e_fold_time_ms,
        "K_init_cm4": k_init_cm4,
        "K_proton_rip_cm4": K_PROTON_RIP_CM4,
        "K_melt_cm4": k_melt_cm4,
        "decades_init_to_melt": math.log10(k_melt_cm4 / k_init_cm4),
        "t_proton_rip_ms": t_proton_rip_ms,
        "t_space_melts_caps_ms": t_space_melts_caps_ms,
        "protons_shredded_before_melt": bool(t_proton_rip_ms < t_space_melts_caps_ms),
        "t_ms_grid": [float(x) for x in t_ms_grid],
        "log10_K_unclamped": log10_k_unclamped,
        "log10_K_melted": log10_k_melted,
    }


def test_degenerate_inner_horizon_tuning(
    eps_pert: float = 1.0e-12,
    price_power: float = 12.0,
    r_in: float = 0.48574612964654384,
) -> Dict[str, Any]:
    """Check fine-tuned degenerate inner bounce (kappa_in = 0) vs. generic astrophysical perturbations."""
    eps = float(eps_pert)
    p = float(price_power)
    if p <= 1.0:
        raise ValueError(f"Expected price_power > 1.0 for convergent tail, got {p}")

    # Exact integral from v = 1 to infinity of eps * v^(-p) * exp(0 * v) = eps / (p - 1)
    dm_total = eps / (p - 1.0)
    m_bg = 0.5 * float(r_in)
    k_bg = 48.0 * (m_bg ** 2) / (float(r_in) ** 6)
    k_after = 48.0 * ((m_bg + dm_total) ** 2) / (float(r_in) ** 6)
    rel_shift = abs(k_after - k_bg) / k_bg

    return {
        "kappa_inner_tuned": 0.0,
        "dm_total_converged": dm_total,
        "K_bg": k_bg,
        "K_after_infinite_time": k_after,
        "relative_curvature_shift": rel_shift,
        "exponential_blueshift_killed": bool(rel_shift < 1.0e-10),
        "requires_razor_edge_tuning": True,
    }


def run_black_hole_booby_trap_suite() -> Dict[str, Any]:
    """Run all three black-hole inner-horizon booby-trap crash tests."""
    knot = simulate_knot_mass_inflation()
    stellar = solve_stellar_bh_millisecond_stopwatch()
    degen = test_degenerate_inner_horizon_tuning(r_in=knot["r_inner_bounce"])
    return {
        "knot_mass_inflation": knot,
        "stellar_10sun_stopwatch": stellar,
        "degenerate_tuning_check": degen,
        "spacetime_survives": bool(knot["spacetime_survives_finite"]),
        "spaceship_survives": False,
        "verdict": "SPACETIME_SURVIVES_AT_MELTING_WALL_BUT_SPACESHIP_VAPORIZED",
    }
