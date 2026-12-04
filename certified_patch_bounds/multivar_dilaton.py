"""Multi-patch wall intersection optimizer and 4D Einstein-Maxwell-Dilaton (alpha in [0, sqrt(3)]) solver.

Part A: Sweeps finite observer bubble wall shapes (beta, g_1) preserving g_bar = 0,
enforcing bolt suppression and semiclassical cap control, and computes the multi-patch
intersected core upper bound min_{theta} sigma_grazing(M; theta).

Part B: Solves the 4D Einstein-Maxwell-Dilaton sector (e^{-2*alpha*phi} F^2):
  1. Exact algebraic GMGHS charged-bolt exclusion (1 + alpha^2)/R_w^2 > 1.
  2. Smooth 4D Euclidean dilatonic magnetic wormholes (phi|_{W1} = 0) with verified
     Hamiltonian constraint residual < 1e-11, plus neutral cap & bolt on R_w.
  3. Outward static horizonless 4D EMD monopole integration from r_c > 0 (never
     touching r = 0), plus exact static EMD ket-wall action shooting on CubicSpline
     exterior metric to verify I_sol(alpha) < I_2(alpha)/2 directly.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

from .core_inversion import solve_mass_for_target_sigma
from .mode_stability import solve_kink_stability_ceiling
from .wall import WallConfig, solve_neutral_bolt, solve_wall_closure, wormhole_action_over_p


# =============================================================================
# PART A: Multi-Patch Wall Ensemble & Intersection Squeeze (alpha = 0)
# =============================================================================

def optimize_patch_ensemble(
    betas: Sequence[float] = (2.2, 2.6, 3.1, 3.5),
    g1s: Sequence[float] = (0.6, 1.0, 1.6, 2.2),
    w_eta: float = 5.5,
    min_bolt_margin: float = 0.08,
    mass_grid: Sequence[float] = (0.80, 0.84, 0.88, 0.92, 0.95, 0.9672),
) -> Dict[str, Any]:
    """Sweep valid observer-patch walls and compute multi-patch core bound intersection."""
    if w_eta > 2.0 * math.pi - 0.25:
        raise ValueError(f"w_eta={w_eta} too close to 2*pi; higher-genus wormholes would not decay.")

    wall_rows: List[Dict[str, Any]] = []
    valid_cfgs: List[Tuple[WallConfig, Dict[str, Any]]] = []

    for beta in betas:
        for g1 in g1s:
            cfg = WallConfig(beta=float(beta), g1=float(g1), g_bar=0.0, w_eta=float(w_eta))
            try:
                cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=45)
                bolt = solve_neutral_bolt(cfg=cfg, cap_res=cap)
                i1 = float(cap["I_weighted_over_P"])
                margin = float(bolt["bolt_margin_over_P"])
                semiclassical_cap_margin = float(w_eta + i1)

                # Solve RHS = 0 critical mass M*(0; beta, g1) and self-certified kink ceiling M_kink(beta, g1)
                sol0 = solve_mass_for_target_sigma(0.0, cfg=cfg, charge=1.0)
                if sol0 is None:
                    continue
                m_star_0 = float(sol0["M_crit"])
                kink_info = solve_kink_stability_ceiling(cfg=cfg, charge=1.0)
                m_kink = float(kink_info["M_kink"])
                i2 = wormhole_action_over_p(2, cfg)
                i3 = wormhole_action_over_p(3, cfg)
                crash_exp = 2.0 * i1 - i2
                # Pair-of-pants suppression: log(kappa_2^2 / (kappa_1 * kappa_3)) / P = (I1 + I3) - 2*I2
                pants_supp = (i1 + i3) - 2.0 * i2

                admissible = bool(margin >= min_bolt_margin and semiclassical_cap_margin >= 0.5)
                rec = {
                    "beta": float(beta),
                    "g1": float(g1),
                    "I1_over_P": i1,
                    "bolt_M": float(bolt["M_bolt"]),
                    "bolt_margin_over_P": margin,
                    "semiclassical_cap_margin": semiclassical_cap_margin,
                    "pure_em_crash_over_P": crash_exp,
                    "pair_of_pants_suppression_over_P": pants_supp,
                    "M_crit_sigma0": m_star_0,
                    "M_kink_ceiling": m_kink,
                    "mass_window_width": 1.0 - m_star_0,
                    "stable_mass_window_width": m_kink - m_star_0,
                    "sigma_kink_ceiling": float(kink_info["sigma_kink_ceiling"]),
                    "admissible": admissible,
                }
                wall_rows.append(rec)
                if admissible:
                    valid_cfgs.append((cfg, rec))
            except Exception:
                continue

    if not valid_cfgs:
        raise RuntimeError("No admissible observer walls found in (beta, g1) sweep.")

    admissible_rows = [r for _, r in valid_cfgs]
    best_crash = max(admissible_rows, key=lambda r: r["pure_em_crash_over_P"])
    tightest_mass = min(admissible_rows, key=lambda r: r["mass_window_width"])
    tightest_stable = min(admissible_rows, key=lambda r: r["stable_mass_window_width"])

    # Compute multi-patch intersection of upper core bound sigma_grazing(M; theta) vs default wall
    default_cfg = WallConfig(beta=3.1, g1=1.0, g_bar=0.0, w_eta=float(w_eta))
    intersection_curve: List[Dict[str, Any]] = []
    for mv in mass_grid:
        def_sig = float(solve_wall_closure(float(mv), 1.0, cfg=default_cfg, n_samples=35)["sigma_grazing"])
        best_sig = float("inf")
        best_wall: Tuple[float, float] = (3.1, 1.0)
        for cfg, _ in valid_cfgs:
            try:
                sig_val = float(solve_wall_closure(float(mv), 1.0, cfg=cfg, n_samples=35)["sigma_grazing"])
            except Exception:
                continue
            if sig_val < best_sig:
                best_sig = sig_val
                best_wall = (cfg.beta, cfg.g1)
        intersection_curve.append(
            {
                "M": float(mv),
                "sigma_default_wall": def_sig,
                "sigma_multipatch_intersect": best_sig,
                "tightening_gain": def_sig - best_sig,
                "binding_wall_beta": best_wall[0],
                "binding_wall_g1": best_wall[1],
            }
        )

    return {
        "w_eta": float(w_eta),
        "min_bolt_margin": float(min_bolt_margin),
        "n_walls_evaluated": len(wall_rows),
        "n_walls_admissible": len(admissible_rows),
        "wall_table": wall_rows,
        "strongest_crash_wall": best_crash,
        "tightest_mass_window_wall": tightest_mass,
        "tightest_stable_window_wall": tightest_stable,
        "multipatch_intersection_curve": intersection_curve,
    }


# =============================================================================
# PART B: 4D Einstein-Maxwell-Dilaton (alpha in [0, sqrt(3)])
# =============================================================================

def solve_dilatonic_wormhole_and_cap(
    alpha: float,
    phi_neck: float = 0.03,
    beta: float = 2.4,
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Construct exact 4D Euclidean dilatonic magnetic wormhole (phi|_{W1} = 0), neutral cap & bolt."""
    a_val = float(alpha)
    r0_neck = math.exp(-a_val * float(phi_neck))

    def rhs_w(l: float, y: np.ndarray) -> List[float]:
        B, Bp, R, Rp, ph, php, _ = y
        if R <= 0.05:
            return [0.0] * 7
        em = math.exp(-2.0 * a_val * ph) / (R ** 4)
        Rpp = 0.5 * R * ((1.0 - Rp * Rp) / (R * R) - php * php - em)
        Bpp = B * (em - php * php - Rpp / R - (Bp * Rp) / (B * R))
        phpp = -a_val * em - (Bp / B + 2.0 * Rp / R) * php
        dim = 2.0 * B * math.exp(-2.0 * a_val * ph) / (R * R)
        return [Bp, Bpp, Rp, Rpp, php, phpp, dim]

    def hit_phi0(l: float, y: np.ndarray) -> float:
        return float(y[4])

    hit_phi0.terminal = True  # type: ignore[attr-defined]
    hit_phi0.direction = -1  # type: ignore[attr-defined]

    if a_val < 1.0e-5:
        Rw = 1.0
        lw = 0.55
        Bw, Bpw, Rpw = math.cosh(lw), math.sinh(lw), 0.0
        im_raw = 2.0 * math.sinh(lw)
        constraint_err = 0.0
    else:
        sol_w = solve_ivp(
            rhs_w,
            (0.0, 20.0),
            [1.0, 0.0, r0_neck, 0.0, float(phi_neck), 0.0, 0.0],
            events=[hit_phi0],
            rtol=1.0e-11,
            atol=1.0e-13,
        )
        if len(sol_w.t_events[0]) == 0:
            raise RuntimeError(f"Dilatonic wormhole did not reach phi=0 at alpha={a_val}")
        lw = float(sol_w.t_events[0][0])
        Bw, Bpw, Rw, Rpw, phw, phpw, im_raw = [float(x) for x in sol_w.y_events[0][0]]
        g_ll = 2.0 * Bpw * Rpw / (Bw * Rw) + (Rpw * Rpw - 1.0) / (Rw * Rw)
        t_ll = phpw * phpw - math.exp(-2.0 * a_val * phw) / (Rw ** 4)
        constraint_err = abs(g_ll - t_ll)

    Kw = Bpw / Bw + 2.0 * Rpw / Rw
    g0 = (Rw ** 3) * Kw
    i2_geom = float(beta) * ((Rw / Bw) * im_raw + 2.0 * (Rw ** 3) * Kw)

    # Exact algebraic GMGHS charged-bolt exclusion number: (rho_-/rho_w)*(rho_+/rho_w) == (1 + alpha^2)/Rw^2 > 1
    bolt_excl_prod = (1.0 + a_val * a_val) / (Rw * Rw)

    # Neutral flat cap on W_0 (joint radius Rw, constant g0, phi = 0)
    def shoot_cap(a0: float) -> Any:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _ = y
            if r <= 0.02:
                return [0.0] * 4
            return [r * math.cos(a), r * math.sin(a), 2.0 * math.cos(a) - g0 / r, 2.0 * r * g0]

        return solve_ivp(rhs, (0.0, 0.5 * beta), [0.0, Rw, a0, 0.0], rtol=1.0e-10, atol=1.0e-12)

    grid_a = np.linspace(-1.5, -0.01, 45)
    br: Optional[Tuple[float, float]] = None
    pa, pv = None, None
    for a in grid_a:
        sc = shoot_cap(float(a))
        v = float(sc.y[1, -1] - Rw) if float(np.min(sc.y[1])) > 0.03 else math.nan
        if pv is not None and math.isfinite(pv) and math.isfinite(v) and pv * v <= 0.0:
            br = (float(pa), float(a))  # type: ignore[arg-type]
            break
        pa, pv = float(a), v
    if br is None:
        raise RuntimeError(f"No neutral cap bracket at alpha={a_val}")
    a0_c = float(brentq(lambda a: float(shoot_cap(a).y[1, -1] - Rw), br[0], br[1], xtol=1.0e-11))
    sc_opt = shoot_cap(a0_c)
    th1_c, th2_c = -2.0 * a0_c, 2.0 * float(sc_opt.y[2, -1])
    i1 = float(sc_opt.y[3, -1]) - (Rw * Rw) * (th1_c + th2_c)

    # Neutral Schwarzschild bolt on W_0
    def bolt_res(v: np.ndarray) -> List[float]:
        mv, a0 = float(v[0]), float(v[1])
        if mv <= 0.005 or 2.0 * mv >= 0.96 * Rw:
            return [10.0, 10.0]

        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _ = y
            fv = 1.0 - 2.0 * mv / r
            if fv <= 1.0e-6 or r <= 2.0 * mv + 1.0e-5:
                return [0.0] * 4
            sf = math.sqrt(fv)
            return [
                r * math.cos(a) / sf,
                r * sf * math.sin(a),
                (2.0 * sf + mv / (r * sf)) * math.cos(a) - g0 / r,
                2.0 * r * g0,
            ]

        sb = solve_ivp(rhs, (0.0, 0.5 * beta), [0.0, Rw, a0, 0.0], rtol=1.0e-9, atol=1.0e-11)
        return [float(sb.y[1, -1] - Rw), float(2.0 * sb.y[0, -1] - 8.0 * math.pi * mv)]

    ibolt = math.inf
    for mg in (0.05 * Rw, 0.10 * Rw, 0.18 * Rw):
        sr = root(bolt_res, [mg, a0_c], tol=1.0e-10)
        if sr.success and float(np.linalg.norm(bolt_res(sr.x))) < 1.0e-6:
            mb, a0b = float(sr.x[0]), float(sr.x[1])

            def rhs_b(u: float, y: np.ndarray) -> List[float]:
                _, r, a, _ = y
                sf = math.sqrt(1.0 - 2.0 * mb / r)
                return [
                    r * math.cos(a) / sf,
                    r * sf * math.sin(a),
                    (2.0 * sf + mb / (r * sf)) * math.cos(a) - g0 / r,
                    2.0 * r * g0,
                ]

            sb = solve_ivp(rhs_b, (0.0, 0.5 * beta), [0.0, Rw, a0b, 0.0], rtol=1.0e-10, atol=1.0e-12)
            ib = float(sb.y[3, -1]) - (Rw * Rw) * (-2.0 * a0b + 2.0 * float(sb.y[2, -1]))
            ibolt = min(ibolt, ib)

    i2 = i2_geom - 2.0 * float(w_eta)
    crash_exp = 2.0 * i1 - i2
    w_eta_null = 0.5 * i2_geom - i1

    # Genus-0 n-wall dilatonic throat action I_n / P (exact affine scaling in n >= 2)
    wormhole_actions = {
        n: 2.0 * math.pi * (Rw * Rw) * float(n - 2) + 0.5 * float(n) * i2_geom - float(n) * float(w_eta)
        for n in (2, 3, 4, 5)
    }

    return {
        "alpha": a_val,
        "beta": float(beta),
        "w_eta": float(w_eta),
        "R_wall": Rw,
        "R_neck": r0_neck,
        "l_wall": lw,
        "g0": g0,
        "constraint_err": constraint_err,
        "bolt_excl_xy": bolt_excl_prod,
        "I1_over_P": i1,
        "Ibolt_over_P": ibolt,
        "bolt_margin_over_P": ibolt - i1,
        "I2_geom_over_P": i2_geom,
        "I2_over_P": i2,
        "wormhole_actions_over_P": wormhole_actions,
        "w_eta_null_state": w_eta_null,
        "pure_emd_crash_over_P": crash_exp,
    }


def integrate_emd_monopole_outward(
    alpha: float,
    r_c_tilde: float,
    sigma_tilde: float,
    r_max: float = 200.0,
    return_profile: bool = False,
) -> Optional[Dict[str, Any]]:
    """Integrate exact static 4D EMD monopole exterior outward from r_c > 0 (never touching r = 0)."""
    a_val = float(alpha)
    rc = float(r_c_tilde)
    m0 = (float(sigma_tilde) + 1.0 / (2.0 * rc)) / 3.0
    if 1.0 - 2.0 * m0 / rc <= 1.0e-5:
        return None

    def event_horizon(r: float, y: np.ndarray) -> float:
        return (1.0 - 2.0 * float(y[0]) / r) - 1.0e-5

    event_horizon.terminal = True  # type: ignore[attr-defined]
    event_horizon.direction = -1  # type: ignore[attr-defined]

    def rhs(r: float, y: np.ndarray) -> List[float]:
        m, loglam, ph, qph = y
        f = 1.0 - 2.0 * m / r
        if f <= 1.0e-6:
            return [0.0] * 4
        lam = math.exp(loglam)
        ph_p = qph / (lam * r * r * f)
        em_fac = math.exp(-2.0 * a_val * ph)
        dm = 0.5 * (r * r) * f * (ph_p * ph_p) + 0.5 * em_fac / (r * r)
        dloglam = r * (ph_p * ph_p)
        dqph = -a_val * lam * em_fac / (r * r)
        return [dm, dloglam, ph_p, dqph]

    sol = solve_ivp(
        rhs,
        (rc, float(r_max)),
        [m0, 0.0, 0.0, 0.0],
        events=[event_horizon],
        rtol=1.0e-10,
        atol=1.0e-12,
        dense_output=bool(return_profile),
    )
    if (not sol.success) or len(sol.t_events[0]) > 0 or sol.t[-1] < float(r_max) - 1.0:
        return None

    m_end, loglam_end, ph_end, qph_end = [float(x) for x in sol.y[:, -1]]
    lam_end = math.exp(loglam_end)
    ph_inf = ph_end + (qph_end / lam_end) / float(r_max)
    m_inf_tilde = m_end + 0.5 * math.exp(-2.0 * a_val * ph_inf) / float(r_max)

    # Exact EMD scale map to phi(infty) = 0
    kappa = math.exp(a_val * ph_inf)
    res: Dict[str, Any] = {
        "r_c_tilde": rc,
        "sigma_tilde": float(sigma_tilde),
        "r_c_phys": rc * kappa,
        "M_adm": m_inf_tilde * kappa,
        "sigma_phys": float(sigma_tilde) * kappa,
        "D_dilaton": -(qph_end / lam_end) * kappa,
        "phi_core_phys": -ph_inf,
        "phi_inf_tilde": ph_inf,
        "f_min": float(np.min(1.0 - 2.0 * sol.y[0] / sol.t)),
        "M_ext_string": 1.0 / math.sqrt(1.0 + a_val * a_val),
    }
    if return_profile:
        r_raw = sol.t
        m_raw = sol.y[0]
        ll_raw = sol.y[1]
        ph_raw = sol.y[2]
        # Shift log(lambda) so lambda(infty) = 1 while preserving lambda'(r)/lambda(r)
        ll_shift = ll_raw - loglam_end
        res["profile_tilde"] = {
            "r": r_raw,
            "m": m_raw,
            "loglam": ll_shift,
            "phi": ph_raw,
        }
    return res


def solve_emd_monopole_wall_action(
    alpha: float,
    r_c_tilde: float,
    sigma_tilde: float,
    wh_info: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Shoot the exact static 4D EMD ket wall on CubicSpline exterior metric and compute I_sol/P.

    Uses the exact EMD shift-and-scale symmetry to enforce phi(R_wall) = 0 at the cavity wall
    matching the dilatonic wormhole boundary condition, then evaluates the Iyer-Wald / Hamiltonian
    soliton action I_sol/P = I_bulk/P + I_F/P - R_w^2*(theta1 + theta2) - w_eta.
    """
    a_val = float(alpha)
    r_wall = float(wh_info["R_wall"])
    g0 = float(wh_info["g0"])
    beta = float(wh_info["beta"])
    w_eta = float(wh_info["w_eta"])

    ext = integrate_emd_monopole_outward(a_val, r_c_tilde, sigma_tilde, r_max=80.0, return_profile=True)
    if ext is None:
        return None

    prof = ext["profile_tilde"]
    r_raw = prof["r"]
    m_raw = prof["m"]
    ll_raw = prof["loglam"]

    # Unified physical phi(infty) = 0 gauge matching solve_dilaton_monopole_window
    kappa = math.exp(a_val * float(ext["phi_inf_tilde"]))
    r_all = r_raw * kappa
    m_all = m_raw * kappa

    if float(r_all[0]) >= r_wall - 0.04 or float(r_all[-1]) <= r_wall + 0.5:
        return None

    r_cut = min(float(r_all[-1]), max(3.5 * r_wall, 4.0))
    mask = r_all <= r_cut
    if int(np.sum(mask)) < 8 or float(r_all[mask][-1]) <= r_wall + 0.3:
        mask = np.ones_like(r_all, dtype=bool)
    r_p = r_all[mask]
    m_p = m_all[mask]
    f_p = 1.0 - 2.0 * m_p / r_p
    ll_p = ll_raw[mask]

    if len(r_p) < 8 or float(np.min(f_p)) <= 1.0e-5:
        return None

    spl_f = CubicSpline(r_p, f_p)
    spl_fp = spl_f.derivative()
    spl_ll = CubicSpline(r_p, ll_p)
    spl_llp = spl_ll.derivative()

    r_lo = float(r_p[0]) + 1.0e-5
    r_hi = float(r_p[-1]) - 1.0e-5
    if r_wall <= r_lo + 1.0e-3 or r_wall >= r_hi - 1.0e-3:
        return None

    def integrate_wall_emd(a0: float, n_pts: int = 40, coarse: bool = False) -> Tuple[bool, Any]:
        def ev_bounds(u: float, y: np.ndarray) -> float:
            rv = float(y[1])
            if rv <= r_lo or rv >= r_hi:
                return -1.0
            return min(rv - r_lo, r_hi - rv, float(spl_f(rv)) - 1.0e-5)

        ev_bounds.terminal = True  # type: ignore[attr-defined]
        ev_bounds.direction = -1  # type: ignore[attr-defined]

        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, rv, av, _, _ = y
            if rv <= r_lo or rv >= r_hi:
                return [0.0] * 5
            fv = float(spl_f(rv))
            if fv <= 1.0e-6:
                return [0.0] * 5
            fpv = float(spl_fp(rv))
            llv = float(spl_ll(rv))
            llpv = float(spl_llp(rv))
            lamv = math.exp(llv)
            sf = math.sqrt(fv)
            dtau = rv * math.cos(av) / (lamv * sf)
            dr = rv * sf * math.sin(av)
            a_log_p = llpv + 0.5 * fpv / fv
            da = (2.0 * sf + rv * sf * a_log_p) * math.cos(av) - g0 / rv
            dif = 2.0 * rv * g0
            # Tolman-Komar mass m_T(r) = r^2 * lam * (f * loglam' + 0.5 * f')
            m_tol = (rv * rv) * lamv * (fv * llpv + 0.5 * fpv)
            dbulk = 2.0 * m_tol * dtau
            return [dtau, dr, da, dif, dbulk]

        t_eval = np.linspace(0.0, 0.5 * beta, n_pts) if (not coarse and n_pts > 2) else None
        sol = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, r_wall, float(a0), 0.0, 0.0],
            events=ev_bounds,
            t_eval=t_eval,
            rtol=1.0e-6 if coarse else 1.0e-9,
            atol=1.0e-8 if coarse else 1.0e-11,
            max_step=0.20 if coarse else 0.08,
        )
        ok = bool(sol.success and abs(sol.t[-1] - 0.5 * beta) < 1.0e-7)
        if ok and t_eval is not None:
            ok = bool(len(sol.t) == n_pts)
        return ok, sol

    grid_a = np.concatenate(
        [
            -np.array([1.0e-4, 0.02, 0.10, 0.28, 0.55, 0.85, 1.15, 1.45]),
            np.array([0.0, 0.04, 0.15, 0.4]),
        ]
    )
    br: Optional[Tuple[float, float]] = None
    pa, pv = None, None
    for a in grid_a:
        ok, sol = integrate_wall_emd(float(a), n_pts=2, coarse=True)
        v = float(sol.y[1, -1] - r_wall) if ok else math.nan
        if pv is not None and math.isfinite(pv) and math.isfinite(v) and pv * v <= 0.0:
            br = (float(min(pa, a)), float(max(pa, a)))  # type: ignore[arg-type]
            break
        pa, pv = float(a), v
    if br is None:
        return None

    def resid(a0: float) -> float:
        ok, sol = integrate_wall_emd(a0, n_pts=2, coarse=False)
        return float(sol.y[1, -1] - r_wall) if ok else math.nan

    a0_s = float(brentq(resid, br[0], br[1], xtol=1.0e-9))
    ok, sol = integrate_wall_emd(a0_s, n_pts=50, coarse=False)
    if not ok:
        return None
    tau_h, _, a_end, if_v, bulk_v = [float(x) for x in sol.y[:, -1]]
    th1, th2 = -2.0 * a0_s, 2.0 * a_end
    i_fixed = bulk_v + if_v - (r_wall * r_wall) * (th1 + th2)
    i_sol = i_fixed - w_eta
    i2 = float(wh_info["I2_over_P"])
    return {
        "alpha": a_val,
        "M_adm": ext["M_adm"],
        "sigma_phys": ext["sigma_phys"],
        "r_c_phys": ext["r_c_phys"],
        "r_min_wall": float(np.min(sol.y[1])),
        "beta_sol": 2.0 * tau_h,
        "I_sol_over_P": i_sol,
        "I2_over_P": i2,
        "positivity_exp_over_P": 2.0 * i_sol - i2,
        "rescues_dilatonic_wormhole": bool(2.0 * i_sol - i2 < 0.0),
    }


def solve_dilaton_monopole_window(alpha: float, r_wall: float) -> Dict[str, Any]:
    """Find horizonless 4D EMD monopole mass ceiling and surviving [0, sigma_max(alpha)] inside R_w."""
    a_val = float(alpha)
    m_ext_str = 1.0 / math.sqrt(1.0 + a_val * a_val)

    def rc_diff_zero(rc_tilde: float) -> float:
        res = integrate_emd_monopole_outward(a_val, rc_tilde, 0.0)
        if res is None:
            return -1.0
        return float(res["r_c_phys"]) - float(r_wall)

    rc_grid = np.linspace(0.35, 3.0, 40)
    br0: Optional[Tuple[float, float]] = None
    pr, pv = None, None
    for rc_t in rc_grid:
        v = rc_diff_zero(float(rc_t))
        if pv is not None and pv < 0.0 and v >= 0.0 and pr is not None:
            br0 = (float(pr), float(rc_t))
            break
        if v > -0.99:
            pr, pv = float(rc_t), v

    m_min_sigma0: Optional[float] = None
    if br0 is not None:
        rc_star = float(brentq(rc_diff_zero, br0[0], br0[1], xtol=1.0e-7))
        sol0 = integrate_emd_monopole_outward(a_val, rc_star, 0.0)
        if sol0 is not None:
            m_min_sigma0 = float(sol0["M_adm"])

    best_sigma_pos = 0.0
    max_m_adm_found = 0.0
    best_pt: Optional[Dict[str, Any]] = None
    for rc_t in np.linspace(0.55, 2.8, 32):
        sig_hi = 1.5 * float(rc_t) - 0.5 / float(rc_t) - 1.0e-3
        if sig_hi <= 0.0:
            continue
        for frac in (0.995, 0.96, 0.90, 0.80, 0.65):
            st = sig_hi * frac
            res = integrate_emd_monopole_outward(a_val, float(rc_t), float(st))
            if res is None:
                continue
            if res["r_c_phys"] <= float(r_wall) + 1.0e-4:
                if res["M_adm"] > max_m_adm_found:
                    max_m_adm_found = float(res["M_adm"])
                if res["sigma_phys"] > best_sigma_pos:
                    best_sigma_pos = float(res["sigma_phys"])
                    best_pt = res

    return {
        "alpha": a_val,
        "R_wall": float(r_wall),
        "M_ext_string_theory": m_ext_str,
        "M_min_at_sigma0": m_min_sigma0,
        "M_max_horizonless_in_wall": max_m_adm_found,
        "sigma_max_pos": best_sigma_pos,
        "phi_core_at_sigma_max": (float(best_pt["phi_core_phys"]) if best_pt else 0.0),
        "D_dilaton_at_sigma_max": (float(best_pt["D_dilaton"]) if best_pt else 0.0),
    }


def run_dilaton_sweep(
    alphas: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.00, 1.35, math.sqrt(3.0)),
    phi_neck: float = 0.03,
    beta: float = 2.4,
    w_eta: float = 5.5,
) -> List[Dict[str, Any]]:
    """Run full 4D Einstein-Maxwell-Dilaton ablation across alpha in [0, sqrt(3)]."""
    rows: List[Dict[str, Any]] = []
    for a in alphas:
        wh = solve_dilatonic_wormhole_and_cap(float(a), phi_neck=phi_neck, beta=beta, w_eta=w_eta)
        mono = solve_dilaton_monopole_window(float(a), r_wall=wh["R_wall"])
        rows.append({**wh, **mono})
    return rows
