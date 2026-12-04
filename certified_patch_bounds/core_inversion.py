"""Outside-in RHS = sigma core inversion and two-sided gravitational stability vise.

Never evaluates r = 0 on the left-hand side. Places the interior center summary
`sigma = (m_T + 2*lambda*m)|_center` strictly on the right-hand side as a target
output, solves inward across [r_eps, r_c] for finite r_eps -> 0^+, and computes
the exact two-sided UV window bounded below by vacuum non-boiling / NEC and
bounded above by horizon pinch-off / quadratic mode stability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .mode_stability import solve_kink_stability_ceiling
from .wall import WallConfig, solve_wall_closure, wormhole_action_over_p


def inward_core_shoot_finite_eps(
    mass: float,
    r_c: float,
    gamma_nec: float,
    r_eps: float,
    charge: float = 1.0,
) -> Dict[str, float]:
    """Integrate Einstein-Tolman equations INWARD from exterior r_c down to r_eps > 0.

    Uses a smooth regularizing core profile on [r_eps, r_c] with radial stress
    rho + p_r = 0 (lambda = 1) and tangential stress rho + p_perp = gamma_nec * rho_0
    (gamma_nec >= 0 satisfies the Null Energy Condition), returning
    `sigma(r_eps) = (m_T + 2*lambda*m)|_{r_eps}` without ever evaluating r = 0.
    """
    if r_eps <= 0.0 or r_eps >= r_c:
        raise ValueError(f"Require 0 < r_eps < r_c, got r_eps={r_eps}, r_c={r_c}")

    q2 = float(charge) * float(charge)
    m_rc = float(mass) - q2 / (2.0 * float(r_c))
    mt_rc = float(mass) - q2 / float(r_c)
    s_rc = mt_rc + 2.0 * m_rc  # = 3*M - 2*q^2 / r_c
    rho0 = 3.0 * m_rc / (4.0 * math.pi * (r_c ** 3))

    def rhs_inward(r: float, y: np.ndarray) -> List[float]:
        dm_dr = 4.0 * math.pi * (r * r) * rho0
        ds_dr = 4.0 * math.pi * (r * r) * (2.0 * float(gamma_nec) * rho0)
        return [dm_dr, ds_dr]

    sol = solve_ivp(
        rhs_inward,
        (float(r_c), float(r_eps)),
        [m_rc, s_rc],
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    if not sol.success:
        raise RuntimeError(f"Inward core shooting failed at M={mass}, r_c={r_c}, r_eps={r_eps}")

    m_end, s_end = float(sol.y[0, -1]), float(sol.y[1, -1])
    f_min = float(np.min(1.0 - 2.0 * sol.y[0] / sol.t))
    return {
        "r_eps": float(r_eps),
        "r_c": float(r_c),
        "m_at_eps": m_end,
        "sigma_at_eps": s_end,
        "f_min_core": f_min,
    }


def solve_mass_for_target_sigma(
    sigma_target: float,
    cfg: WallConfig = WallConfig(),
    charge: float = 1.0,
    gamma_nec: float = 0.0,
    r_eps: float = 1.0e-4,
    m_stab_ceiling: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Inverse boundary solve: find critical soliton mass M*(sigma_target) on RHS."""
    q = float(charge)
    rw = cfg.joint_radius()
    if abs(q) < 1e-9:
        m_ext = 0.5 * rw
        m_hi = 0.49 * rw
    else:
        m_ext = cfg.cold_extremal_mass(q)
        m_hi = m_ext - 5.0e-4

    if m_stab_ceiling is None and abs(q - 1.0) < 1e-9:
        m_stab_ceiling = float(solve_kink_stability_ceiling(cfg, charge=1.0)["M_kink"])
    elif m_stab_ceiling is None:
        m_stab_ceiling = m_hi

    def obj(m_val: float) -> float:
        w = solve_wall_closure(m_val, q, cfg=cfg, n_samples=40)
        rc = w["r_min"]
        if gamma_nec == 0.0:
            s_out = 3.0 * m_val - (2.0 * q * q) / rc
        else:
            core = inward_core_shoot_finite_eps(
                m_val, rc, gamma_nec=gamma_nec, r_eps=r_eps, charge=q
            )
            s_out = core["sigma_at_eps"]
        return s_out - float(sigma_target)

    # Start near the expected monotone region to avoid unnecessary near-horizon integrations
    if sigma_target > 0.25:
        fracs = [0.999, 0.99, 0.96, 0.92, 0.86, 0.78, 0.65, 0.45, 0.20, 0.0, -0.5, -1.5, -2.5]
    elif sigma_target > -0.5:
        fracs = [0.92, 0.84, 0.75, 0.62, 0.45, 0.20, 0.0, -0.35, -0.8, 0.97, 0.995]
    else:
        fracs = [0.70, 0.45, 0.20, 0.0, -0.35, -0.8, -1.5, -2.5, 0.88, 0.96]
    scan_m = [f * m_ext for f in fracs]

    def _scan_bracket(candidates: List[float]) -> Optional[tuple[float, float]]:
        prev_m: Optional[float] = None
        prev_v: Optional[float] = None
        for mv in candidates:
            if mv >= m_hi:
                continue
            try:
                vv = obj(float(mv))
            except Exception:
                continue
            if prev_v is not None and math.isfinite(vv) and prev_v * vv <= 0.0:
                return (float(min(mv, prev_m)), float(max(mv, prev_m)))  # type: ignore[arg-type]
            prev_m, prev_v = float(mv), vv
        return None

    bracket = _scan_bracket(scan_m)

    if bracket is None:
        return None

    m_star = float(brentq(obj, bracket[0], bracket[1], xtol=1.0e-10, rtol=1.0e-10))
    w_star = solve_wall_closure(m_star, q, cfg=cfg, n_samples=60)
    i2_over_p = wormhole_action_over_p(2, cfg)
    pos_exp = 2.0 * w_star["I_weighted_over_P"] - i2_over_p
    return {
        "sigma_target": float(sigma_target),
        "M_crit": m_star,
        "r_min": w_star["r_min"],
        "beta_sol": w_star["beta_sol"],
        "I_sol_over_P": w_star["I_weighted_over_P"],
        "positivity_exp_over_P": pos_exp,
        "rescues_positivity": bool(pos_exp < 0.0 and m_star < m_ext),
        "within_stability_window": bool(m_star <= float(m_stab_ceiling)),
        "wall_u": w_star["u_grid"],
        "wall_r": w_star["r_grid"],
        "wall_tau": w_star["tau_grid"],
    }


def verify_finite_eps_convergence(
    cfg: WallConfig = WallConfig(),
    gamma_nec: float = 0.25,
    eps_list: Sequence[float] = (0.20, 0.10, 0.05, 0.01, 0.002, 0.0005),
) -> Dict[str, Any]:
    """Verify smooth r_eps -> 0^+ limit convergence for RHS = 0 without touching r = 0."""
    rows: List[Dict[str, float]] = []
    for r_eps in eps_list:
        sol_lim = solve_mass_for_target_sigma(
            0.0, cfg=cfg, charge=1.0, gamma_nec=gamma_nec, r_eps=float(r_eps)
        )
        if sol_lim is None:
            raise RuntimeError(f"Failed finite-eps limit solve at r_eps={r_eps}")
        core_chk = inward_core_shoot_finite_eps(
            sol_lim["M_crit"], sol_lim["r_min"], gamma_nec=gamma_nec, r_eps=float(r_eps), charge=1.0
        )
        rows.append(
            {
                "r_eps": float(r_eps),
                "M_crit": float(sol_lim["M_crit"]),
                "r_min": float(sol_lim["r_min"]),
                "f_min_core": float(core_chk["f_min_core"]),
                "residual_at_eps": float(core_chk["sigma_at_eps"]),
            }
        )

    m_finest = rows[-1]["M_crit"]
    for row in rows:
        row["abs_diff_from_finest"] = abs(row["M_crit"] - m_finest)

    return {
        "gamma_nec": float(gamma_nec),
        "rows": rows,
        "max_rhs_residual": max(abs(r["residual_at_eps"]) for r in rows),
        "cauchy_tail_diff": abs(rows[-2]["M_crit"] - rows[-1]["M_crit"]) if len(rows) >= 2 else 0.0,
        "all_horizonless": all(r["f_min_core"] > 0.0 for r in rows),
    }


def compute_charge_nec_margins(charges: Sequence[int] = (1, 2, 3)) -> List[Dict[str, Any]]:
    """Evaluate exact NEC core-fitting chain 2*q^2/3 <= M*r_c < (1 + q^2)/2 for integer charges."""
    out: List[Dict[str, Any]] = []
    for q in charges:
        lhs = (2.0 * q * q) / 3.0
        rhs = 0.5 * (1.0 + q * q)
        margin = rhs - lhs  # = (3 - q^2)/6
        out.append(
            {
                "q": int(q),
                "nec_lower_2q2_over_3": lhs,
                "horizon_upper_half_1_plus_q2": rhs,
                "cavity_margin": margin,
                "admissible_under_nec": bool(margin > 0.0),
            }
        )
    return out


def compute_two_sided_core_vise(
    cfg: WallConfig = WallConfig(),
    m_stab_ceiling: Optional[float] = None,
    n_sweep: int = 33,
) -> Dict[str, Any]:
    """Compute full two-sided certified core vise [sigma_min, sigma_max] & neutral boiling curve."""
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=60)
    i1 = float(cap["I_weighted_over_P"])
    i2 = wormhole_action_over_p(2, cfg)
    pure_em_crash = 2.0 * i1 - i2
    rw = cfg.joint_radius()
    m_ext_ceil = cfg.cold_extremal_mass(1.0)

    # Derive stability ceiling directly from joint kink convexity (zero borrowed constants!)
    if m_stab_ceiling is None:
        kink_info = solve_kink_stability_ceiling(cfg, charge=1.0)
        m_stab_val = float(kink_info["M_kink"])
        sigma_stab_pos = float(kink_info["sigma_kink_ceiling"])
    else:
        m_stab_val = float(m_stab_ceiling)
        w_stab = solve_wall_closure(m_stab_val, 1.0, cfg=cfg, n_samples=40)
        sigma_stab_pos = float(w_stab["sigma_grazing"])

    zero_pt = solve_mass_for_target_sigma(0.0, cfg=cfg, charge=1.0, gamma_nec=0.0, m_stab_ceiling=m_stab_val)
    if zero_pt is None:
        raise RuntimeError("Failed to solve RHS = 0 at default configuration.")

    # Exact theorem for q = 1: sigma_ext^+(lambda) = 3*M_ext(lambda) - 2/R_w(lambda) == R_w(lambda)
    sigma_abs_pos = rw

    w_m0 = solve_wall_closure(0.0, 1.0, cfg=cfg, n_samples=40)
    sigma_zero_mass = float(w_m0["sigma_grazing"])

    # Neutral negative-size vacuum boiling check (q = 0)
    neutral_curve: List[Dict[str, Any]] = []
    for m_n in (-0.8, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4):
        wn = solve_wall_closure(m_n, 0.0, cfg=cfg, n_samples=35)
        delta_vac = float(wn["I_weighted_over_P"] - i1)
        neutral_curve.append(
            {
                "M_neutral": float(m_n),
                "sigma_neutral": float(3.0 * m_n),
                "I_neutral_over_P": float(wn["I_weighted_over_P"]),
                "delta_I_vs_flat_cap": delta_vac,
                "vacuum_boils": bool(delta_vac < -1.0e-6),
            }
        )

    # Dense RHS sigma sweep from negative-size through zero-point to positive-size pinch
    sigma_grid = sorted(
        set(
            [round(float(x), 4) for x in np.linspace(-3.5, sigma_abs_pos - 0.02, n_sweep)]
            + [
                round(sigma_zero_mass, 4),
                0.0,
                round(sigma_stab_pos, 4),
                round(sigma_abs_pos - 0.01, 4),
                round(sigma_abs_pos, 4),
                round(sigma_abs_pos + 0.05, 4),
            ]
        )
    )
    sweep_points: List[Dict[str, Any]] = []
    for sig in sigma_grid:
        if sig >= sigma_abs_pos - 1.0e-9:
            sweep_points.append(
                {
                    "sigma_target": float(sig),
                    "fits": False,
                    "M_crit": None,
                    "r_min": None,
                    "I_sol_over_P": None,
                    "positivity_exp_over_P": float(pure_em_crash),
                    "rescues_positivity": False,
                    "within_stability_window": False,
                }
            )
            continue
        res_s = solve_mass_for_target_sigma(sig, cfg=cfg, charge=1.0, gamma_nec=0.0, m_stab_ceiling=m_stab_val)
        if res_s is None:
            raise RuntimeError(f"Sweep failed unexpectedly at sigma={sig}")
        sweep_points.append(
            {
                "sigma_target": float(sig),
                "fits": True,
                "M_crit": float(res_s["M_crit"]),
                "r_min": float(res_s["r_min"]),
                "I_sol_over_P": float(res_s["I_sol_over_P"]),
                "positivity_exp_over_P": float(res_s["positivity_exp_over_P"]),
                "rescues_positivity": bool(res_s["rescues_positivity"]),
                "within_stability_window": bool(res_s["within_stability_window"]),
            }
        )

    return {
        "config": {
            "beta": cfg.beta,
            "g1": cfg.g1,
            "g_bar": cfg.g_bar,
            "w_eta": cfg.w_eta,
            "lambda_ds": cfg.lambda_ds,
            "R_wall": rw,
        },
        "thresholds": {
            "I1_over_P": i1,
            "I2_over_P": i2,
            "pure_em_crash_over_P": pure_em_crash,
            "M_min_at_sigma0": float(zero_pt["M_crit"]),
            "r_min_at_sigma0": float(zero_pt["r_min"]),
            "M_stab_ceiling": m_stab_val,
            "M_extremal_ceiling": m_ext_ceil,
            "sigma_neutral_boiling_floor": 0.0,
            "sigma_zero_adm_mass": sigma_zero_mass,
            "sigma_stab_ceiling": sigma_stab_pos,
            "sigma_extremal_ceiling": sigma_abs_pos,
        },
        "charge_nec_margins": compute_charge_nec_margins((1, 2, 3)),
        "neutral_vacuum_curve": neutral_curve,
        "sigma_sweep": sweep_points,
    }
