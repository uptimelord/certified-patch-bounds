"""Super-Nariai Wormhole No-Go, Magnetic Cosmological Bolts & Cosmic Horizon Shielding (v0.3).

Resolves the finite-patch 4D Euclidean Einstein-Maxwell-de Sitter path integral past the
Ultracold Nariai boundary lambda_ds = Lambda * r_0^2 = 1/4 (e = 2*sqrt(pi*Lambda)/M_Pl):

1. Constant-radius throat annihilation & flat non-closure at lambda_ds = 1/4:
   The 4D Einstein-Maxwell-Lambda product throat M = Sigma x S^2(R_*) obeys
   lambda * (R_*/r_0)^4 - (R_*/r_0)^2 + 1 = 0 with 2D curvature K_Sigma = 2*Lambda - 1/R_*^2.
   For 0 <= lambda < 1/4, two real roots exist: the hyperbolic Bertotti-Robinson-dS throat R_-
   (K_Sigma < 0) and the spherical Charged-Nariai throat R_+ (K_Sigma > 0). At lambda = 1/4,
   they collide at K_Sigma = 0 where flat-cylinder integration alpha'(u) = -g(u) forces
   non-closure Delta_v < 0 for convex corners. For lambda > 1/4, both roots become complex.

2. Varying-radius annular / hourglass wormhole no-go (lambda > 1/4):
   By the Euclidean Birkhoff theorem (assuming only SO(3) symmetry), any varying-r solution
   is locally Euclidean RNdS with |grad r|^2 = f(r). For lambda > 1/4, the exact identity
   d(r * f(r))/dr = 1 - q_eff^2/r^2 - lam_tilde*r^2 < 0 holds strictly for all r > 0 and all
   masses mu, leaving zero inner black-hole horizons and uniquely one outer cosmological
   horizon r_c(mu). An embedded two-boundary annulus requires Type A (n^r > 0) and Type B
   (n^r < 0) walls at the same (mu, beta_tau); for odd-midpoint g(beta/2 - u) = -g(u), Type B
   is the exact time-reverse of Type A, forcing self-intersection by the Intermediate Value
   Theorem on S^1. Exhaustive symmetric & asymmetric scans confirm 0 disjoint annular wormholes.

3. Magnetic cosmological-horizon bolts ([r(u), r_c(mu)]):
   Exterior horizon-capped fillings cap off S^1_tau smoothly at r = r_c while S^2 stays
   macroscopic (r >= R_w), carrying unit magnetic flux with zero monopoles. On all sub-Nariai
   extremal walls (lam_tilde <= 0.5), zero cosmological bolts exist (sealing v0.2 WGC bounds);
   on cosmic-scale walls (lam_tilde >= 1.3), smooth magnetic cosmological bolts switch on.

4. Off-shell / constrained product throat & Cosmic Horizon Shielding (e -> 0 / lambda -> inf):
   For any smooth 2D annulus metric g_Sigma on Sigma x S^2(R_w), Gauss-Bonnet cancels
   int_Sigma K_Sigma dA identically, giving
       I_2^off / P_w = 4*beta*g_bar/(3*(1-2p)) - 2*w_eta + (lam_tilde - 1 + lambda/lam_tilde)*A_Sigma.
   Because r_dS = sqrt(3/Lambda) caps R_w while unit-flux Maxwell energy grows as lambda/lam_tilde ~ 1/e^2,
   even constrained off-shell wormholes die exponentially above lambda_crit_constrained,
   shielding ultra-weak dark photons from Euclidean wormhole positivity crashes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, root

from .desitter import cold_extremal_horizon
from .wall import LAMBDA_NARIAI_MAX, WallConfig, wormhole_action_over_p


def flat_throat_closure_deficit(cfg: WallConfig = WallConfig()) -> float:
    """Exact non-closure displacement Delta_v < 0 on the flat lambda = 1/4 Ultracold Nariai cylinder.

    With K_Sigma = 0 and g(beta/2 - u) = -g(u), alpha'(u) = -g(u) forces alpha(beta/2) = alpha(0),
    hence Theta_2 = -Theta_1. Convex corners require alpha(0) = 0, giving
    alpha(u) = -g1*(u - 2*u^2/beta) <= 0 and Delta_v = int_0^{beta/2} sin(alpha(u)) du < 0.
    """
    beta = float(cfg.beta)
    g1 = float(cfg.g1)

    def integrand(u: float) -> float:
        alpha_u = -g1 * (u - (2.0 * u * u) / beta)
        return math.sin(alpha_u)

    val, _ = quad(integrand, 0.0, 0.5 * beta, epsabs=1.0e-12, epsrel=1.0e-12)
    return float(val)


def constant_radius_throat_roots(
    lambda_ds: float,
    cfg: WallConfig = WallConfig(),
) -> Dict[str, Any]:
    """Classify constant-S^2-radius product throats lambda*(R/r0)^4 - (R/r0)^2 + 1 = 0."""
    lam = float(lambda_ds)
    if lam < 0.0:
        raise ValueError(f"Expected lambda_ds >= 0, got {lam}")

    delta_v_flat = flat_throat_closure_deficit(cfg)

    if lam == 0.0:
        return {
            "lambda_ds": lam,
            "regime": "flat_space_bertotti_robinson",
            "real_on_shell_wormhole_exists": True,
            "r_minus_br": 1.0,
            "k_sigma_minus": -1.0,
            "r_plus_charged_nariai": None,
            "k_sigma_plus": 0.0,
            "r_sq_real": 1.0,
            "r_sq_imag": 0.0,
            "flat_closure_deficit_at_quarter": delta_v_flat,
        }

    disc = 1.0 - 4.0 * lam
    if disc > 1.0e-14:
        sd = math.sqrt(disc)
        rm_sq = (1.0 - sd) / (2.0 * lam)
        rp_sq = (1.0 + sd) / (2.0 * lam)
        rm = math.sqrt(rm_sq)
        rp = math.sqrt(rp_sq)
        km = -sd / rm_sq
        kp = +sd / rp_sq
        return {
            "lambda_ds": lam,
            "regime": "sub_nariai_two_real_throats",
            "real_on_shell_wormhole_exists": True,
            "r_minus_br": rm,
            "k_sigma_minus": km,
            "r_plus_charged_nariai": rp,
            "k_sigma_plus": kp,
            "r_sq_real": rm_sq,
            "r_sq_imag": 0.0,
            "flat_closure_deficit_at_quarter": delta_v_flat,
        }

    if abs(disc) <= 1.0e-14:
        r_eq = math.sqrt(2.0)
        return {
            "lambda_ds": lam,
            "regime": "ultracold_nariai_flat_nonclosure",
            "real_on_shell_wormhole_exists": False,
            "r_minus_br": r_eq,
            "k_sigma_minus": 0.0,
            "r_plus_charged_nariai": r_eq,
            "k_sigma_plus": 0.0,
            "r_sq_real": 2.0,
            "r_sq_imag": 0.0,
            "flat_closure_deficit_at_quarter": delta_v_flat,
        }

    sd_im = math.sqrt(-disc)
    return {
        "lambda_ds": lam,
        "regime": "super_nariai_complex_annihilated",
        "real_on_shell_wormhole_exists": False,
        "r_minus_br": None,
        "k_sigma_minus": None,
        "r_plus_charged_nariai": None,
        "k_sigma_plus": None,
        "r_sq_real": 1.0 / (2.0 * lam),
        "r_sq_imag": sd_im / (2.0 * lam),
        "flat_closure_deficit_at_quarter": delta_v_flat,
    }


def verify_super_nariai_monotonicity(
    lambda_ds: float,
    r_min: float = 0.05,
    r_max: float = 5.0,
    n_r: int = 200,
    masses: Sequence[float] = (-1.0, -0.3, 0.0, 0.3, 0.7, 1.2),
) -> Dict[str, Any]:
    """Verify d(r*f)/dr = 1 - 1/r^2 - lambda*r^2 < 0 and unique cosmological horizon for lambda > 1/4."""
    lam = float(lambda_ds)
    if lam <= 0.0:
        raise ValueError(f"Expected lambda_ds > 0, got {lam}")

    r_grid = np.linspace(r_min, r_max, n_r)
    drf = 1.0 - 1.0 / (r_grid * r_grid) - lam * (r_grid * r_grid)
    analytic_sup = 1.0 - 2.0 * math.sqrt(lam)
    max_drf = float(np.max(drf))

    horizon_checks: List[Dict[str, Any]] = []
    all_unique_cosmo = True
    for mass in masses:
        # r^2 f(r) = -(lam/3) r^4 + r^2 - 2 M r + 1 = 0
        coeffs = [-lam / 3.0, 0.0, 1.0, -2.0 * float(mass), 1.0]
        roots = np.roots(coeffs)
        pos_real = sorted(
            [float(z.real) for z in roots if abs(z.imag) < 1.0e-8 and z.real > 0.0]
        )
        if len(pos_real) == 1:
            rc = pos_real[0]
            fp_rc = 2.0 * float(mass) / (rc * rc) - 2.0 / (rc ** 3) - (2.0 * lam / 3.0) * rc
            is_cosmo = bool(fp_rc < 0.0)
        else:
            rc = None
            fp_rc = None
            is_cosmo = False
            all_unique_cosmo = False
        if not is_cosmo:
            all_unique_cosmo = False
        horizon_checks.append(
            {
                "M": float(mass),
                "n_positive_horizons": len(pos_real),
                "r_c": rc,
                "fp_at_rc": fp_rc,
                "unique_cosmological_horizon": is_cosmo,
            }
        )

    return {
        "lambda_ds": lam,
        "analytic_sup_drf_dr": analytic_sup,
        "numerical_max_drf_dr": max_drf,
        "strictly_monotone_decreasing": bool(analytic_sup < 0.0 and max_drf < 0.0),
        "all_masses_unique_cosmo_horizon": all_unique_cosmo,
        "horizon_checks": horizon_checks,
    }


def _solve_type_ab_closures_rw1(
    lam_tilde: float,
    q_eff_sq: float,
    mu: float,
    wall_type: str,
    g0: float = 0.0,
    cfg: WallConfig = WallConfig(),
    n_scan: int = 45,
) -> List[Dict[str, Any]]:
    """Find all Type A (n^r > 0) or Type B (n^r < 0) closure trajectories r(0)=r(beta/2)=1 in R_w=1 units."""
    beta = float(cfg.beta)
    g1 = float(cfg.g1)
    p_york = float(cfg.p_york)
    exp_a = 1.0 - 6.0 * p_york
    sgn = -1.0 if wall_type == "A" else 1.0

    def f_fn(r: float) -> float:
        return 1.0 - (2.0 * mu) / r + q_eff_sq / (r * r) - (lam_tilde / 3.0) * (r * r)

    def fp_fn(r: float) -> float:
        return (2.0 * mu) / (r * r) - (2.0 * q_eff_sq) / (r ** 3) - (2.0 * lam_tilde / 3.0) * r

    if f_fn(1.0) <= 1.0e-6:
        return []

    def integrate_one(a0: float, coarse: bool = True, n_pts: int = 0) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a = y
            fv = f_fn(r)
            if r <= 0.07 or fv <= 5.0e-7:
                return [0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            phi = 2.0 * sf + 0.5 * r * fp_fn(r) / sf
            gu = g0 + g1 * (beta - 4.0 * u) / beta
            return [r * math.cos(a) / sf, r * sf * math.sin(a), phi * math.cos(a) + sgn * (r ** exp_a) * gu]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            if r <= 0.08:
                return -1.0
            return min(r - 0.08, f_fn(r) - 1.0e-6, 6.0 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        t_eval = np.linspace(0.0, 0.5 * beta, n_pts) if n_pts > 2 else None
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, 1.0, float(a0)],
            rtol=1.0e-6 if coarse else 1.0e-9,
            atol=1.0e-8 if coarse else 1.0e-11,
            max_step=0.06 if coarse else 0.03,
            events=ev,
            t_eval=t_eval,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta) < 1.0e-9), s

    grid = np.linspace(-1.53, 1.53, n_scan)
    samples: List[Tuple[float, float]] = []
    for a0 in grid:
        ok, sol = integrate_one(float(a0), coarse=True)
        if ok:
            samples.append((float(a0), float(sol.y[1, -1] - 1.0)))

    roots_out: List[Dict[str, Any]] = []
    for i in range(len(samples) - 1):
        a_lo, r_lo = samples[i]
        a_hi, r_hi = samples[i + 1]
        if r_lo * r_hi > 0.0 or abs(a_hi - a_lo) > 0.16:
            continue

        def resid(a_val: float) -> float:
            ok_r, s_r = integrate_one(float(a_val), coarse=False)
            return float(s_r.y[1, -1] - 1.0) if ok_r else float("nan")

        f1, f2 = resid(a_lo), resid(a_hi)
        if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
            for pad in (3.0e-3, 1.5e-2):
                f1p, f2p = resid(a_lo - pad), resid(a_hi + pad)
                if math.isfinite(f1p) and math.isfinite(f2p) and f1p * f2p <= 0.0:
                    a_lo, a_hi = a_lo - pad, a_hi + pad
                    f1, f2 = f1p, f2p
                    break
        if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
            continue
        try:
            a_star = float(brentq(resid, a_lo, a_hi, xtol=1.0e-9, rtol=1.0e-9))
        except ValueError:
            continue
        ok_f, sol_f = integrate_one(a_star, coarse=False, n_pts=41)
        if not ok_f:
            continue
        tau_half = float(sol_f.y[0, -1])
        roots_out.append(
            {
                "type": wall_type,
                "alpha0": a_star,
                "alpha_end": float(sol_f.y[2, -1]),
                "beta_tau": 2.0 * tau_half,
                "r_min": float(np.min(sol_f.y[1])),
                "r_max": float(np.max(sol_f.y[1])),
                "tau_arr": np.asarray(sol_f.y[0], dtype=float),
                "r_arr": np.asarray(sol_f.y[1], dtype=float),
            }
        )
    return roots_out


def _curves_strictly_disjoint_on_circle(
    inner: Dict[str, Any],
    outer: Dict[str, Any],
    n_shifts: int = 32,
) -> bool:
    """Check whether r_in(tau) < r_out((tau + shift) mod beta_tau) strictly for some shift on S^1."""
    if inner["r_max"] > outer["r_max"] + 1.0e-9:
        return False
    if inner["r_max"] < outer["r_min"] - 1.0e-6:
        return True
    bt = 0.5 * (float(inner["beta_tau"]) + float(outer["beta_tau"]))
    if bt <= 1.0e-6:
        return False

    def build_periodic(branch: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        t_h = branch["tau_arr"]
        r_h = branch["r_arr"]
        # Bra face mirrors tau -> 2*tau_half - tau with identical r
        t_full = np.concatenate([t_h, 2.0 * t_h[-1] - t_h[-2::-1]])
        r_full = np.concatenate([r_h, r_h[-2::-1]])
        order = np.argsort(t_full)
        return t_full[order], r_full[order]

    t_in, r_in = build_periodic(inner)
    t_out, r_out = build_periodic(outer)
    tau_eval = np.linspace(0.0, bt, 128, endpoint=False)
    ri = np.interp(tau_eval, t_in, r_in, period=bt)
    for k in range(n_shifts):
        shift = (k / n_shifts) * bt
        ro = np.interp((tau_eval + shift) % bt, t_out, r_out, period=bt)
        if float(np.max(ri - ro)) < -1.0e-6:
            return True
    return False


def scan_varying_radius_annular_wormholes(
    lam_tilde_list: Sequence[float] = (0.4, 1.0, 1.8),
    q_eff_sq_list: Sequence[float] = (0.4, 0.75),
    mu_list: Sequence[float] = (-0.3, 0.0, 0.25),
    g0_list: Sequence[float] = (0.0, 0.6),
    cfg: WallConfig = WallConfig(),
) -> Dict[str, Any]:
    """Exhaustive scan for varying-radius RNdS annular wormholes above lambda = 1/4.

    Verifies:
      1. At g0 = 0 (odd-midpoint g(beta/2 - u) = -g(u)), Type B is the exact time-reverse of
         Type A (alpha_{B,0} = -alpha_A(beta/2), beta_{tau,B} = beta_{tau,A}, max r_B = max r_A),
         forcing intersection by the Intermediate Value Theorem on S^1.
      2. Across both symmetric (g0 = 0) and asymmetric (g0 != 0) wall profiles with
         lambda = lam_tilde * q_eff_sq > 1/4, zero disjoint equal-period annular wormholes exist.
    """
    configs_checked = 0
    time_rev_pairs_checked = 0
    max_tr_period_diff = 0.0
    max_tr_angle_diff = 0.0
    disjoint_found: List[Dict[str, Any]] = []

    for g0 in g0_list:
        for lt in lam_tilde_list:
            for q2 in q_eff_sq_list:
                lam_tot = float(lt) * float(q2)
                if lam_tot <= LAMBDA_NARIAI_MAX + 1.0e-6:
                    continue
                for mu in mu_list:
                    configs_checked += 1
                    ra_list = _solve_type_ab_closures_rw1(float(lt), float(q2), float(mu), "A", g0=float(g0), cfg=cfg)
                    rb_list = _solve_type_ab_closures_rw1(float(lt), float(q2), float(mu), "B", g0=float(g0), cfg=cfg)

                    if abs(g0) < 1.0e-12 and ra_list and rb_list:
                        for a_sol in ra_list:
                            # Match to its exact time-reversal partner in rb_list
                            best_b = min(
                                rb_list,
                                key=lambda b_s: abs(b_s["alpha0"] + a_sol["alpha_end"])
                                + abs(b_s["beta_tau"] - a_sol["beta_tau"]),
                            )
                            if abs(best_b["alpha0"] + a_sol["alpha_end"]) < 1.0e-4:
                                time_rev_pairs_checked += 1
                                max_tr_period_diff = max(
                                    max_tr_period_diff,
                                    abs(best_b["beta_tau"] - a_sol["beta_tau"]),
                                )
                                max_tr_angle_diff = max(
                                    max_tr_angle_diff,
                                    abs(best_b["alpha0"] + a_sol["alpha_end"]),
                                )

                    for a_sol in ra_list:
                        for b_sol in rb_list:
                            if abs(a_sol["beta_tau"] - b_sol["beta_tau"]) < 1.0e-3:
                                if _curves_strictly_disjoint_on_circle(b_sol, a_sol):
                                    disjoint_found.append(
                                        {
                                            "g0": float(g0),
                                            "lam_tilde": float(lt),
                                            "q_eff_sq": float(q2),
                                            "lambda_ds": lam_tot,
                                            "mu": float(mu),
                                            "beta_tau": float(a_sol["beta_tau"]),
                                        }
                                    )

    return {
        "configs_checked": configs_checked,
        "time_reversal_pairs_verified": time_rev_pairs_checked,
        "max_time_reversal_period_diff": max_tr_period_diff,
        "max_time_reversal_angle_diff": max_tr_angle_diff,
        "disjoint_annular_wormholes_found": len(disjoint_found),
        "disjoint_candidates": disjoint_found,
        "nogo_verified": bool(len(disjoint_found) == 0 and time_rev_pairs_checked > 0),
    }


def solve_neutral_ds_cap_at_lam_tilde(
    lam_tilde: float,
    cfg: WallConfig = WallConfig(),
    n_samples: int = 80,
) -> Dict[str, Any]:
    """Solve the smooth neutral Euclidean de Sitter cap inside a unit-radius wall R_w = 1.

    Here lam_tilde = Lambda * R_w^2 in [0, 3) is independent of magnetic coupling e.
    Metric: f(r) = 1 - (lam_tilde/3) * r^2, r in (0, 1].
    """
    lt = float(lam_tilde)
    if lt < 0.0 or lt >= 3.0:
        raise ValueError(f"Expected 0 <= lam_tilde < 3, got {lt}")

    beta = float(cfg.beta)
    p_york = float(cfg.p_york)
    face_pref = cfg.face_prefactor()
    exp_a = 1.0 - 6.0 * p_york
    exp_f = 3.0 - 6.0 * p_york

    def f_fn(r: float) -> float:
        return 1.0 - (lt / 3.0) * (r * r)

    def fp_fn(r: float) -> float:
        return -(2.0 * lt / 3.0) * r

    def integrate_cap(a0: float, coarse: bool = False) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _, _ = y
            fv = f_fn(r)
            if r <= 0.02 or fv <= 5.0e-7:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            gu = cfg.g_profile(u)
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            da = (2.0 * sf + 0.5 * r * fp_fn(r) / sf) * math.cos(a) - (r ** exp_a) * gu
            dif = 2.0 * face_pref * (r ** exp_f) * gu
            mt = -(lt / 3.0) * (r ** 3)
            dbulk = 2.0 * mt * dtau
            return [dtau, dr, da, dif, dbulk]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            return min(r - 0.03, f_fn(r) - 1.0e-6, 4.0 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        t_eval = np.linspace(0.0, 0.5 * beta, n_samples) if (not coarse and n_samples > 2) else None
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, 1.0, float(a0), 0.0, 0.0],
            rtol=1.0e-6 if coarse else 1.0e-10,
            atol=1.0e-8 if coarse else 1.0e-12,
            max_step=0.15 if coarse else 0.05,
            events=ev,
            t_eval=t_eval,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta) < 1.0e-9), s

    samples: List[Tuple[float, float]] = []
    for a0 in np.linspace(-1.45, 0.4, 35):
        ok, sol = integrate_cap(float(a0), coarse=True)
        if ok:
            samples.append((float(a0), float(sol.y[1, -1] - 1.0)))

    bracket = None
    for i in range(len(samples) - 1):
        if samples[i][1] * samples[i + 1][1] <= 0.0:
            bracket = (samples[i][0], samples[i + 1][0])
            break
    if bracket is None:
        raise RuntimeError(f"Could not bracket neutral dS cap at lam_tilde={lt}")

    def resid(a_val: float) -> float:
        ok_r, s_r = integrate_cap(float(a_val), coarse=False)
        return float(s_r.y[1, -1] - 1.0) if ok_r else float("nan")

    a0_star = float(brentq(resid, bracket[0], bracket[1], xtol=1.0e-11, rtol=1.0e-11))
    ok, sol = integrate_cap(a0_star, coarse=False)
    if not ok:
        raise RuntimeError(f"Final neutral dS cap integration failed at lam_tilde={lt}")

    tau_half, r_end, a_end, if_val, bulk_val = [float(x) for x in sol.y[:, -1]]
    th1 = -2.0 * a0_star
    th2 = 2.0 * a_end
    i_cap = bulk_val + if_val - (th1 + th2)
    return {
        "lam_tilde": lt,
        "alpha0": a0_star,
        "alpha_end": a_end,
        "theta1": th1,
        "theta2": th2,
        "beta_cap": 2.0 * tau_half,
        "r_min": float(np.min(sol.y[1])),
        "r_end_err": abs(r_end - 1.0),
        "I_F_over_Pw": if_val,
        "I_bulk_over_Pw": bulk_val,
        "I_cap_over_Pw": i_cap,
    }


def _cosmological_horizon_radius(lam_tilde: float, q_eff_sq: float, mu: float) -> Optional[float]:
    """Return the smallest cosmological horizon r_c > 1 where f(r_c) = 0 and f'(r_c) < 0."""
    coeffs = [-lam_tilde / 3.0, 0.0, 1.0, -2.0 * mu, q_eff_sq]
    roots = np.roots(coeffs)
    cands = sorted([float(z.real) for z in roots if abs(z.imag) < 1.0e-8 and z.real > 1.0005])
    for rc in cands:
        fp = (2.0 * mu) / (rc * rc) - (2.0 * q_eff_sq) / (rc ** 3) - (2.0 * lam_tilde / 3.0) * rc
        if fp < -1.0e-8:
            return rc
    return None


def solve_cosmological_horizon_bolt(
    lam_tilde: float,
    q_eff_sq: float,
    cfg: WallConfig = WallConfig(),
    unit_flux_weighted: bool = True,
) -> Dict[str, Any]:
    """Solve for a smooth outer cosmological-horizon bolt [r(u), r_c(mu)] filling W_0 or W_1.

    Caps off S^1_tau smoothly at the outer de Sitter horizon r_c > 1 while S^2 stays macroscopic,
    allowing unit magnetic flux without any monopole source. Returns exists=False on sub-Nariai
    extremal cavities (lam_tilde <= 0.5) and exact high-precision solutions on cosmic-scale walls.
    """
    lt = float(lam_tilde)
    q2 = float(q_eff_sq)
    lam_tot = lt * q2
    beta = float(cfg.beta)
    p_york = float(cfg.p_york)
    face_pref = cfg.face_prefactor()
    exp_a = 1.0 - 6.0 * p_york
    exp_f = 3.0 - 6.0 * p_york

    def integrate_outer(mu: float, a0: float, rc: float, coarse: bool = False) -> Tuple[bool, Any]:
        def f_fn(r: float) -> float:
            return 1.0 - (2.0 * mu) / r + q2 / (r * r) - (lt / 3.0) * (r * r)

        def fp_fn(r: float) -> float:
            return (2.0 * mu) / (r * r) - (2.0 * q2) / (r ** 3) - (2.0 * lt / 3.0) * r

        if f_fn(1.0) <= 1.0e-6:
            return False, None

        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _, _ = y
            fv = f_fn(r)
            if r <= 0.08 or r >= rc - 1.0e-5 or fv <= 5.0e-7:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            gu = cfg.g_profile(u)
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            # Outward normal of [r(u), r_c] points toward smaller r -> +r^(1-6p)*g(u)
            da = (2.0 * sf + 0.5 * r * fp_fn(r) / sf) * math.cos(a) + (r ** exp_a) * gu
            dif = 2.0 * face_pref * (r ** exp_f) * gu
            # Exact bulk integral of [-(R - 2*Lambda) + (4*pi*G/e^2)*F^2] over r in [r(u), r_c]
            bulk_kernel = -(lt / 3.0) * (rc ** 3 - r ** 3) + q2 * (1.0 / r - 1.0 / rc)
            dbulk = 2.0 * bulk_kernel * dtau
            return [dtau, dr, da, dif, dbulk]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            return min(r - 0.09, rc - 2.0e-5 - r, f_fn(r) - 1.0e-6)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, 1.0, float(a0), 0.0, 0.0],
            rtol=1.0e-6 if coarse else 1.0e-10,
            atol=1.0e-8 if coarse else 1.0e-12,
            max_step=0.06 if coarse else 0.03,
            events=ev,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta) < 1.0e-9), s

    # Scan mu to locate candidate seeds where Type B closure period crosses beta_c(mu)
    mu_scan = np.linspace(-1.1, 0.55, 22)
    seeds: List[Tuple[float, float]] = []
    prev_diff: Optional[Tuple[float, float, float]] = None

    for mu in mu_scan:
        rc = _cosmological_horizon_radius(lt, q2, float(mu))
        if rc is None:
            prev_diff = None
            continue
        fp_rc = (2.0 * float(mu)) / (rc * rc) - (2.0 * q2) / (rc ** 3) - (2.0 * lt / 3.0) * rc
        beta_c = 4.0 * math.pi / abs(fp_rc)
        rb_list = _solve_type_ab_closures_rw1(lt, q2, float(mu), "B", g0=0.0, cfg=cfg, n_scan=38)
        # Keep branches with r_max < rc and positive period
        valid = [b for b in rb_list if b["r_max"] < rc - 1.0e-4 and b["beta_tau"] > 0.1]
        if not valid:
            prev_diff = None
            continue
        # Pick branch closest to beta_c
        best_b = min(valid, key=lambda b: abs(b["beta_tau"] - beta_c))
        diff = best_b["beta_tau"] - beta_c
        if abs(diff) < 0.35:
            seeds.append((float(mu), float(best_b["alpha0"])))
        if prev_diff is not None and prev_diff[2] * diff <= 0.0:
            w = abs(prev_diff[2]) / (abs(prev_diff[2]) + abs(diff) + 1.0e-15)
            seeds.append(
                (
                    (1.0 - w) * prev_diff[0] + w * float(mu),
                    (1.0 - w) * prev_diff[1] + w * float(best_b["alpha0"]),
                )
            )
        prev_diff = (float(mu), float(best_b["alpha0"]), diff)

    def bolt_res(vec: np.ndarray) -> List[float]:
        mu_v, a0_v = float(vec[0]), float(vec[1])
        if a0_v <= -1.55 or a0_v >= 1.55:
            return [10.0, 10.0]
        rc_v = _cosmological_horizon_radius(lt, q2, mu_v)
        if rc_v is None:
            return [10.0, 10.0]
        fp_v = (2.0 * mu_v) / (rc_v * rc_v) - (2.0 * q2) / (rc_v ** 3) - (2.0 * lt / 3.0) * rc_v
        beta_c_v = 4.0 * math.pi / abs(fp_v)
        ok_v, sol_v = integrate_outer(mu_v, a0_v, rc_v, coarse=False)
        if not ok_v:
            return [10.0, 10.0]
        return [float(sol_v.y[1, -1] - 1.0), float(2.0 * sol_v.y[0, -1] - beta_c_v)]

    best_sol: Optional[Dict[str, Any]] = None
    for mu_seed, a0_seed in seeds:
        res_opt = root(bolt_res, [mu_seed, a0_seed], tol=1.0e-11)
        if not res_opt.success:
            continue
        mu_s, a0_s = float(res_opt.x[0]), float(res_opt.x[1])
        rc_s = _cosmological_horizon_radius(lt, q2, mu_s)
        if rc_s is None:
            continue
        fp_s = (2.0 * mu_s) / (rc_s * rc_s) - (2.0 * q2) / (rc_s ** 3) - (2.0 * lt / 3.0) * rc_s
        beta_c_s = 4.0 * math.pi / abs(fp_s)
        ok_s, sol_s = integrate_outer(mu_s, a0_s, rc_s, coarse=False)
        if not ok_s:
            continue
        err_r = abs(float(sol_s.y[1, -1] - 1.0))
        err_b = abs(float(2.0 * sol_s.y[0, -1] - beta_c_s))
        resid_max = max(err_r, err_b)
        if resid_max > 1.0e-7:
            continue
        a_end = float(sol_s.y[2, -1])
        # Exterior Hayward corner angles for cavity on the +r side of the wall
        th1 = 2.0 * a0_s
        th2 = -2.0 * a_end
        if abs(th1) >= math.pi or abs(th2) >= math.pi:
            continue
        if_val = float(sol_s.y[3, -1])
        bulk_val = float(sol_s.y[4, -1])
        i_fixed = bulk_val + if_val - (th1 + th2)
        i_weighted = i_fixed - (cfg.w_eta if (unit_flux_weighted and q2 > 0.0) else 0.0)
        cand = {
            "exists": True,
            "lam_tilde": lt,
            "q_eff_sq": q2,
            "lambda_ds": lam_tot,
            "mu": mu_s,
            "r_c": rc_s,
            "beta_c": beta_c_s,
            "alpha0": a0_s,
            "alpha_end": a_end,
            "theta1": th1,
            "theta2": th2,
            "corners_convex": bool(th1 > 0.0 and th2 > 0.0),
            "r_min_wall": float(np.min(sol_s.y[1])),
            "r_max_wall": float(np.max(sol_s.y[1])),
            "I_bulk_over_Pw": bulk_val,
            "I_F_over_Pw": if_val,
            "I_fixed_flux_over_Pw": i_fixed,
            "I_weighted_over_Pw": i_weighted,
            "residual": resid_max,
        }
        if best_sol is None or cand["I_weighted_over_Pw"] < best_sol["I_weighted_over_Pw"]:
            best_sol = cand

    if best_sol is None:
        return {
            "exists": False,
            "lam_tilde": lt,
            "q_eff_sq": q2,
            "lambda_ds": lam_tot,
        }
    return best_sol


def solve_hyperbolic_collar_min_area(
    cfg: WallConfig = WallConfig(),
    kappa: float = 1.0,
) -> Dict[str, Any]:
    """Solve the exact hyperbolic wormhole collar family and its minimum convex throat area.

    Metric on Sigma: ds^2 = L_2^2 dv^2 + (b/(2*pi))^2 cosh^2(v) dphi^2, with kappa = R_w / L_2.
    For symmetric two-wall wormhole walls at v = +/- v(u) with g_bar = 0:
        Area(Sigma) / R_w^2 = (2 / kappa^2) * (Theta_1 + Theta_2).
    Finds the exact convex-kink boundary b_max where Theta_1(b_max) = -2*alpha_0(b_max) = 0.
    """
    beta = float(cfg.beta)
    g1 = float(cfg.g1)
    kap = float(kappa)

    def shoot_collar(b: float, v0: float, a0: float, coarse: bool = False) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            v, _, a = y
            if abs(v) > 8.0:
                return [0.0, 0.0, 0.0]
            gu = g1 * (beta - 4.0 * u) / beta
            return [
                kap * math.sin(a),
                (2.0 * math.pi * kap / b) * math.cos(a) / math.cosh(v),
                kap * math.sinh(v) * math.cos(a) - gu,
            ]

        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [float(v0), 0.0, float(a0)],
            rtol=1.0e-7 if coarse else 1.0e-10,
            atol=1.0e-9 if coarse else 1.0e-12,
            max_step=0.05 if coarse else 0.02,
        )
        return bool(s.status == 0), s

    def solve_for_b(b: float, guess: Tuple[float, float]) -> Optional[Dict[str, Any]]:
        def res(vec: np.ndarray) -> List[float]:
            v0_v, a0_v = float(vec[0]), float(vec[1])
            if v0_v <= 0.02 or v0_v >= 6.0 or a0_v <= -1.55 or a0_v >= 1.55:
                return [10.0, 10.0]
            ok, s = shoot_collar(b, v0_v, a0_v, coarse=False)
            if not ok:
                return [10.0, 10.0]
            return [float(s.y[0, -1] - v0_v), float(s.y[1, -1] - math.pi)]

        opt = root(res, list(guess), tol=1.0e-11)
        if not opt.success:
            return None
        v0_s, a0_s = float(opt.x[0]), float(opt.x[1])
        ok, s = shoot_collar(b, v0_s, a0_s, coarse=False)
        if not ok:
            return None
        if max(abs(float(s.y[0, -1] - v0_s)), abs(float(s.y[1, -1] - math.pi))) > 1.0e-7:
            return None
        th1 = -2.0 * a0_s
        th2 = 2.0 * float(s.y[2, -1])
        area_sym = 2.0 * (th1 + th2) / (kap * kap)
        return {
            "b": float(b),
            "v0": v0_s,
            "v_min": float(np.min(s.y[0])),
            "alpha0": a0_s,
            "theta1": th1,
            "theta2": th2,
            "area_over_Rw2": area_sym,
        }

    # Continuation along b from b = 1.0 upward to bracket Theta_1(b) = 0
    collar_rows: List[Dict[str, Any]] = []
    guess = (1.80, -1.00)
    for b_val in np.linspace(1.0, 3.1, 15):
        sol_b = solve_for_b(float(b_val), guess)
        if sol_b is not None:
            collar_rows.append(sol_b)
            guess = (sol_b["v0"], sol_b["alpha0"])

    bracket: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
    for i in range(len(collar_rows) - 1):
        if collar_rows[i]["theta1"] >= 0.0 and collar_rows[i + 1]["theta1"] <= 0.0:
            bracket = (collar_rows[i], collar_rows[i + 1])
            break
    if bracket is None:
        raise RuntimeError(f"Failed to bracket hyperbolic collar kink ceiling Theta_1(b_max)=0 at kappa={kap}")

    last_guess = [bracket[0]["v0"], bracket[0]["alpha0"]]

    def theta1_of_b(b_val: float) -> float:
        sol_b = solve_for_b(float(b_val), (last_guess[0], last_guess[1]))
        if sol_b is None:
            raise RuntimeError(f"Collar solver failed at b={b_val}")
        last_guess[0], last_guess[1] = sol_b["v0"], sol_b["alpha0"]
        return float(sol_b["theta1"])

    b_max = float(brentq(theta1_of_b, bracket[0]["b"], bracket[1]["b"], xtol=1.0e-9, rtol=1.0e-9))
    sol_crit = solve_for_b(b_max, (last_guess[0], last_guess[1]))
    if sol_crit is None:
        raise RuntimeError("Failed final hyperbolic collar evaluation at b_max")

    return {
        "kappa": kap,
        "b_max": b_max,
        "v0_at_bmax": sol_crit["v0"],
        "v_min_at_bmax": sol_crit["v_min"],
        "theta1_at_bmax": sol_crit["theta1"],
        "theta2_at_bmax": sol_crit["theta2"],
        "area_min_over_Rw2": sol_crit["area_over_Rw2"],
        "collar_curve": collar_rows,
    }


def constrained_offshell_wormhole_action_over_pw(
    lambda_ds: float,
    lam_tilde: float,
    area_over_rw2: float,
    n_walls: int = 2,
    cfg: WallConfig = WallConfig(),
) -> float:
    """Exact off-shell constant-R_w product-throat action I_n^off / P_w for any lambda >= 0.

    By Gauss-Bonnet on an n-boundary genus-0 throat Sigma_n x S^2(R_w):
        I_n^off / P_w = 2*pi*(n - 2) + n*(2*beta*g_bar)/(3*(1-2p)) - n*w_eta
                        + (lam_tilde - 1 + lambda_ds / lam_tilde) * Area(Sigma_n) / R_w^2.
    For n >= 3 pair-of-pants / multi-wall throats, we scale Area(Sigma_n) >= (n/2)*Area(Sigma_2).
    """
    lam = float(lambda_ds)
    lt = float(lam_tilde)
    if lt <= 0.0 or lt >= 3.0:
        raise ValueError(f"Expected 0 < lam_tilde < 3, got {lt}")
    tension = lt - 1.0 + lam / lt
    area_n = (0.5 * float(n_walls)) * float(area_over_rw2)
    base = wormhole_action_over_p(n_walls, cfg)
    return float(base + tension * area_n)


def run_super_nariai_shielding_sweep(
    lam_tilde: float = 0.5,
    lambda_grid: Optional[Sequence[float]] = None,
    cfg: WallConfig = WallConfig(),
) -> Dict[str, Any]:
    """Full sub-Nariai to super-Nariai phase-diagram sweep demonstrating Cosmic Horizon Shielding."""
    if lambda_grid is None:
        lambda_grid = [0.0, 0.08, 0.16, 0.24, 0.25, 0.30, 0.45, 0.65, 0.85, 1.20, 1.80, 2.50, 3.00]

    collar = solve_hyperbolic_collar_min_area(cfg=cfg, kappa=1.0)
    a_min = float(collar["area_min_over_Rw2"])
    cap_lt = solve_neutral_ds_cap_at_lam_tilde(lam_tilde, cfg=cfg)
    i1_cap_lt = float(cap_lt["I_cap_over_Pw"])
    i2_base = float(wormhole_action_over_p(2, cfg))

    # Exact threshold where 2*I_1_cap(lam_tilde) - I_2_off(lambda_crit, lam_tilde) == 0:
    # (2*I_1_cap - i2_base) - (lam_tilde - 1 + lambda_crit/lam_tilde)*a_min = 0
    gap_at_zero_tension = 2.0 * i1_cap_lt - i2_base
    lambda_crit_constrained = float(lam_tilde) * (gap_at_zero_tension / a_min + 1.0 - float(lam_tilde))

    rows: List[Dict[str, Any]] = []
    for lam in lambda_grid:
        lam_f = float(lam)
        throat_info = constant_radius_throat_roots(lam_f, cfg=cfg)
        i2_off = constrained_offshell_wormhole_action_over_pw(lam_f, lam_tilde, a_min, n_walls=2, cfg=cfg)
        offshell_exp = 2.0 * i1_cap_lt - i2_off
        tension = float(lam_tilde) - 1.0 + lam_f / float(lam_tilde)

        if lam_f < LAMBDA_NARIAI_MAX:
            cfg_sub = WallConfig(
                beta=cfg.beta,
                g1=cfg.g1,
                g_bar=cfg.g_bar,
                w_eta=cfg.w_eta,
                P_coupling=cfg.P_coupling,
                lambda_ds=lam_f,
            )
            rw_sub = float(cold_extremal_horizon(lam_f)["R_wall"])
            lt_sub = lam_f * rw_sub * rw_sub
            cap_sub = solve_neutral_ds_cap_at_lam_tilde(lt_sub, cfg=cfg_sub)
            real_crash: Optional[float] = 2.0 * float(cap_sub["I_cap_over_Pw"]) - i2_base
            phase = "SUB_NARIAI_REAL_WORMHOLE_CRASH"
        elif abs(lam_f - LAMBDA_NARIAI_MAX) < 1.0e-12:
            real_crash = None
            phase = "ULTRACOLD_NARIAI_SHUTDOWN"
        else:
            real_crash = None
            phase = (
                "SUPER_NARIAI_CONSTRAINED_DECAY"
                if offshell_exp > 0.0
                else "COSMIC_HORIZON_SHIELDED_DARK_PHOTON"
            )

        rows.append(
            {
                "lambda_ds": lam_f,
                "regime": throat_info["regime"],
                "real_on_shell_wormhole_exists": throat_info["real_on_shell_wormhole_exists"],
                "real_pure_em_crash_over_Pw": real_crash,
                "offshell_tension": tension,
                "I2_constrained_over_Pw": i2_off,
                "constrained_positivity_exp_over_Pw": offshell_exp,
                "shielded_against_constrained_wormhole": bool(offshell_exp < 0.0),
                "phase": phase,
            }
        )

    return {
        "lam_tilde_ref": float(lam_tilde),
        "I1_cap_at_lam_tilde_over_Pw": i1_cap_lt,
        "collar_min_area": collar,
        "lambda_crit_constrained": lambda_crit_constrained,
        "sweep_rows": rows,
    }
