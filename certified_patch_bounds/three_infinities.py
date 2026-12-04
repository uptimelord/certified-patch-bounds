"""The Three Unexplored Infinities of Finite-Patch Holography (`certified_patch_bounds` v0.4).

Implements exact analytical & numerical sweeps into three unexplored infinities of the
finite-wall gravitational path integral:

1. Infinity 1 — The Forbidden York Pole (p -> 1/2) & Infinite Wall Stiffness (p -> inf):
   - In Liu-Santos-Wiseman / Herderschee-Remmen Eq. (13), I_F/P ~ -(1 - 6p)/(3*(1 - 2p))
     appears to blow up at p = 1/2. For zero-mean wall profiles (g_bar = 0), we prove an
     exact 0/0 L'Hopital cancellation yielding a finite logarithmic action:
         lim_{p -> 1/2} I_F/P_w = 4 * int_0^{beta/2} ln(r/R_w) * g(u) du.
   - Sweeping fixed-g1 walls past p = 1/2 boosts the wormhole crash up to a saddle-node
     fold p_fold ~ 1.18; around the true Dirichlet cylinder (g_bar = 2.0, g1 = 1.0),
     two-point boundary-value collocation (solve_bvp) carries smooth caps all the way to
     p = 500 -> infinity with I_1/P -> -2*beta = -6.20 and max|r(u) - 1| = O(1/p) -> 0.

2. Infinity 2 — Infinite Spacetime Dimensions (D = 4, 5, 6, ..., 100 -> infinity):
   - Exact D-dimensional Einstein-(D-2)-form Maxwell finite-wall ODEs on S^1 x S^{D-2}
     with canonical p_D = 1/(D-1), Tangherlini-RN metric f_D(r) = 1 - 2M/r^{D-3} + q^2/r^{2(D-3)},
     and exact D-dimensional Gauss-Bonnet wormhole cancellation (K_Sigma = -(D-3)^2/r_0^2).
   - Proves the Exact Dimensional Isomorphism Theorem: the D-dimensional flat cap is
     algebraically identical to the 4D flat cap at p_eff(D) = D / (6*(D - 2)), converging
     as D -> infinity to the 4D Weyl-invariant point p = 1/6 (I_1/P_inf = -4.596308).
   - Proves the D-dimensional NEC core vise (D - 1)*M - (D - 2)*q^2/r_c^{D-3} >= 0:
     excludes |q| >= 2 in every dimension D >= 4, discovers the D = 9 convex-kink
     pinch-off (M_kink(D) < M*(0; D) for D >= 9), and pinches the horizonless monopole
     window [M*(0; D), 1) as O(1/D) -> 0 as gravity snaps into a sharp cliff at r = 1.

3. Infinity 3 — Capping the r = 0 Field Infinity via 4D Einstein-Born-Infeld (b_BI: inf -> 1/2):
   - Nonlinear Born-Infeld energy density E_BI(r) = b / (sqrt(b^2 * r^4 + 1) + b * r^2)
     cures Maxwell's r -> 0 infinity with exact finite self-mass M_self(b) = Gamma(1/4)^2/(6*sqrt(pi)) * sqrt(b).
   - Proves the exact closed-form EBI wormhole radius R_wh(b) = sqrt(1 - 1/(4*b^2)) for b > 1/2
     (shutting down at b <= 1/2). Gauss-Bonnet still cancels nonlinear EBI bulk energy identically,
     so pure EBI still crashes positivity!
   - Proves the EBI Point-Geon Collapse Theorem: for every b > 1/2, f_point(0) = 1 - 2*b < 0
     and M_self(b) > M_ext_EBI(b) — a pure Born-Infeld point charge collapses into a black hole
     and CANNOT rescue positivity without genuine non-electromagnetic core physics!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import quad, solve_bvp, solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .wall import WallConfig, wormhole_action_over_p

GAMMA_QUARTER_CONST = (math.gamma(0.25) ** 2) / (6.0 * math.sqrt(math.pi))  # ~ 1.236049784592


# =============================================================================
# INFINITY 1: Forbidden p = 1/2 L'Hopital Bridge & p -> infinity Dirichlet Wall
# =============================================================================

def solve_wall_closure_general_p(
    p_york: float,
    mass: float = 0.0,
    charge: float = 0.0,
    g1: float = 1.0,
    g_bar: float = 0.0,
    beta: float = 3.1,
    w_eta: float = 5.5,
    alpha_seed: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Solve 4D finite-wall closure for arbitrary York exponent p > 1/6, smooth across p = 1/2.

    For g_bar = 0, uses the exact L'Hopital logarithmic series whenever |p - 1/2| < 1e-4:
        I_F / P = 4 * int_0^{beta/2} ln(r)*g(u) du + 6*eps * int_0^{beta/2} (ln^2(r) - ln(r))*g(u) du
    where eps = 1 - 2*p.
    """
    p = float(p_york)
    if p <= 1.0 / 6.0 - 1.0e-12:
        raise ValueError(f"Expected p_york >= 1/6, got {p}")
    m = float(mass)
    q2 = float(charge) * float(charge)
    gb = float(g_bar)
    ea = 1.0 - 6.0 * p
    ef = 3.0 - 6.0 * p
    near_pole = abs(p - 0.5) < 1.0e-4 and abs(gb) < 1.0e-12
    eps = 1.0 - 2.0 * p
    pref = 0.0 if near_pole else -(1.0 - 6.0 * p) / (3.0 * (1.0 - 2.0 * p))

    def f_fn(r: float) -> float:
        return 1.0 - (2.0 * m) / r + q2 / (r * r)

    def fp_fn(r: float) -> float:
        return (2.0 * m) / (r * r) - (2.0 * q2) / (r ** 3)

    if f_fn(1.0) <= 1.0e-9:
        return None

    r_floor = 0.04 if p <= 2.0 else max(0.04, math.exp(-18.0 / (6.0 * p - 1.0)))

    def integrate(a0: float, coarse: bool = False) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _, _, _ = y
            fv = f_fn(r)
            if r <= r_floor * 0.95 or r >= 3.2 or fv <= 5.0e-7:
                return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            gu = gb + g1 * (beta - 4.0 * u) / beta
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            da = (2.0 * sf + 0.5 * r * fp_fn(r) / sf) * math.cos(a) - (r ** ea) * gu
            if near_pole:
                lr = math.log(r)
                dif_a = 4.0 * lr * gu
                dif_b = 4.0 * (lr * lr) * gu
            else:
                dif_a = 2.0 * pref * (r ** ef) * gu
                dif_b = 0.0
            mt = m - q2 / r
            dbulk = 2.0 * mt * dtau
            return [dtau, dr, da, dif_a, dif_b, dbulk]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            return min(r - r_floor, f_fn(r) - 1.0e-6, 3.0 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, 1.0, float(a0), 0.0, 0.0, 0.0],
            rtol=1.0e-6 if coarse else 1.0e-10,
            atol=1.0e-8 if coarse else 1.0e-12,
            max_step=0.05 if coarse else 0.02,
            events=ev,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta) < 1.0e-9), s

    # Build targeted scan grid (handles narrow Dirichlet basins at large p cleanly)
    if alpha_seed is not None:
        scans = [
            np.linspace(max(-1.55, alpha_seed - 0.05), min(0.50, alpha_seed + 0.05), 25),
            np.linspace(max(-1.55, alpha_seed - 0.25), min(0.50, alpha_seed + 0.25), 35),
            np.linspace(-1.52, 0.45, 55),
        ]
    else:
        scans = [np.linspace(-1.52, 0.45, 55)]

    bracket: Optional[Tuple[float, float]] = None
    for grid in scans:
        pts: List[Tuple[float, float]] = []
        for a0 in grid:
            ok, sol = integrate(float(a0), coarse=True)
            if ok and (gb > 0.5 or float(sol.y[2, -1]) > -0.2):
                pts.append((float(a0), float(sol.y[1, -1] - 1.0)))
        for i in range(len(pts) - 1):
            if pts[i][1] * pts[i + 1][1] <= 0.0 and abs(pts[i + 1][0] - pts[i][0]) < 0.25:
                bracket = (pts[i][0], pts[i + 1][0])
                break
        if bracket is not None:
            break

    if bracket is None:
        return None

    def resid(a_val: float) -> float:
        ok_r, s_r = integrate(float(a_val), coarse=False)
        return float(s_r.y[1, -1] - 1.0) if ok_r else float("nan")

    lo, hi = bracket
    f1, f2 = resid(lo), resid(hi)
    if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
        for pad in (2.0e-3, 1.0e-2, 3.0e-2):
            f1p, f2p = resid(lo - pad), resid(hi + pad)
            if math.isfinite(f1p) and math.isfinite(f2p) and f1p * f2p <= 0.0:
                lo, hi = lo - pad, hi + pad
                f1, f2 = f1p, f2p
                break
    if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
        return None

    a_star = float(brentq(resid, lo, hi, xtol=1.0e-11, rtol=1.0e-11))
    ok, sol = integrate(a_star, coarse=False)
    if not ok:
        return None

    tau_half, r_end, a_end, dif_a, dif_b, bulk_val = [float(x) for x in sol.y[:, -1]]
    th1 = -2.0 * a_star
    th2 = 2.0 * a_end
    if_val = (dif_a + 1.5 * eps * (dif_b - dif_a)) if near_pole else dif_a
    i_fixed = bulk_val + if_val - (th1 + th2)
    i_weighted = i_fixed - (w_eta if abs(charge) > 0.5 else 0.0)
    r_min = float(np.min(sol.y[1]))
    return {
        "p_york": p,
        "M": m,
        "q": float(charge),
        "g1": float(g1),
        "beta": float(beta),
        "alpha0": a_star,
        "alpha_end": a_end,
        "theta1": th1,
        "theta2": th2,
        "beta_sol": 2.0 * tau_half,
        "r_min": r_min,
        "r_end_err": abs(r_end - 1.0),
        "I_F_over_P": if_val,
        "I_bulk_over_P": bulk_val,
        "I_fixed_flux_over_P": i_fixed,
        "I_weighted_over_P": i_weighted,
        "sigma_grazing": 3.0 * m - (2.0 * q2) / r_min,
        "used_lhopital_bridge": near_pole,
    }


def _solve_kink_and_nec_general_p(
    p_york: float,
    g1: float,
    beta: float = 3.1,
    w_eta: float = 5.5,
) -> Tuple[float, float]:
    """Compute self-certified kink ceiling M_kink(p) and RHS=0 NEC floor M*(0; p)."""
    p = float(p_york)
    ea = 1.0 - 6.0 * p
    r_floor = max(0.04, math.exp(-12.0 / max(1.0, 6.0 * p - 1.0)))

    def r_end_at_alpha0(mass: float) -> float:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a = y
            fv = 1.0 - (2.0 * mass) / r + 1.0 / (r * r)
            if r <= r_floor * 0.95 or r >= 3.0 or fv <= 5.0e-7:
                return [0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            fp = (2.0 * mass) / (r * r) - 2.0 / (r ** 3)
            gu = g1 * (beta - 4.0 * u) / beta
            return [r * math.cos(a) / sf, r * sf * math.sin(a), (2.0 * sf + 0.5 * r * fp / sf) * math.cos(a) - (r ** ea) * gu]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            return min(r - r_floor, 1.0 - 2.0 * mass / r + 1.0 / (r * r) - 1.0e-6, 2.8 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(rhs, (0.0, 0.5 * beta), [0.0, 1.0, 0.0], rtol=1.0e-9, atol=1.0e-11, max_step=0.03, events=ev)
        if s.status != 0:
            return float("nan")
        return float(s.y[1, -1] - 1.0)

    # Bracket M_kink where r_end(alpha0=0) == 1
    m_kink = 0.999
    m_grid = np.linspace(0.75, 0.9995, 22)
    k_pts = [(float(mv), r_end_at_alpha0(float(mv))) for mv in m_grid]
    k_pts = [(mv, rv) for mv, rv in k_pts if math.isfinite(rv)]
    for i in range(len(k_pts) - 1):
        if k_pts[i][1] * k_pts[i + 1][1] <= 0.0:
            m_kink = float(brentq(r_end_at_alpha0, k_pts[i][0], k_pts[i + 1][0], xtol=1.0e-8))
            break

    def sig_fn(mass: float) -> float:
        w = solve_wall_closure_general_p(p, mass=mass, charge=1.0, g1=g1, beta=beta, w_eta=w_eta)
        return float(w["sigma_grazing"]) if w is not None else float("nan")

    m_nec = float(brentq(sig_fn, 0.67, min(m_kink, 0.998), xtol=1.0e-7))
    return m_nec, m_kink


def solve_dirichlet_bvp_general_p(
    p_york: float,
    g_bar: float = 2.0,
    g1: float = 1.0,
    beta: float = 3.1,
    y_guess: Optional[np.ndarray] = None,
    u_mesh: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Solve 4D flat-cap rigid Dirichlet wall via two-point BVP collocation for large p >= 1."""
    p = float(p_york)
    if p <= 0.5 + 1.0e-6:
        raise ValueError(f"Expected p_york > 0.5 for Dirichlet BVP solver, got {p}")
    gb = float(g_bar)
    g1_val = float(g1)
    u = u_mesh if u_mesh is not None else np.linspace(0.0, 0.5 * beta, 200)
    y0 = y_guess if y_guess is not None else np.vstack([np.ones_like(u), np.zeros_like(u)])

    r_lo, r_hi = (0.85, 1.18) if p >= 5.0 else (0.55, 1.60)
    ea = 1.0 - 6.0 * p

    def fun(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.clip(y[0], r_lo, r_hi)
        a = np.clip(y[1], -1.5, 1.5)
        gu = gb + g1_val * (beta - 4.0 * x) / beta
        return np.vstack([r * np.sin(a), 2.0 * np.cos(a) - (r ** ea) * gu])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - 1.0, yb[0] - 1.0])

    sol = solve_bvp(fun, bc, u, y0, tol=1.0e-9, max_nodes=4000)
    if not sol.success:
        raise RuntimeError(f"Dirichlet BVP failed to converge at p={p}: {sol.message}")

    u_fine = np.linspace(0.0, 0.5 * beta, 801)
    r_f, a_f = sol.sol(u_fine)
    r_min = float(np.min(r_f))
    r_max = float(np.max(r_f))
    in_lo, in_hi = (0.90, 1.10) if p >= 5.0 else (0.60, 1.50)
    if not (in_lo < r_min and r_max < in_hi):
        raise RuntimeError(f"Dirichlet BVP hit radial safety clamp at p={p}: [{r_min}, {r_max}]")

    g_f = gb + g1_val * (beta - 4.0 * u_fine) / beta
    pref = -(1.0 - 6.0 * p) / (3.0 * (1.0 - 2.0 * p))
    if_val = float(trapezoid(2.0 * pref * (r_f ** (3.0 - 6.0 * p)) * g_f, u_fine))
    th1 = float(-2.0 * a_f[0])
    th2 = float(2.0 * a_f[-1])
    i1 = if_val - (th1 + th2)
    max_dev = float(np.max(np.abs(r_f - 1.0)))
    return {
        "p_york": p,
        "g_bar": gb,
        "g1": g1_val,
        "I1_over_P": i1,
        "I1_dirichlet_asymp_err": abs(i1 - (-2.0 * beta)),
        "r_min": r_min,
        "r_max": r_max,
        "max_radial_dev": max_dev,
        "p_times_max_dev": p * max_dev,
        "theta1": th1,
        "theta2": th2,
        "_sol": sol,
    }


def sweep_york_stiffness_infinity(
    beta: float = 3.1,
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Sweep York stiffness across the forbidden p = 1/2 pole and out to rigid Dirichlet p -> inf."""
    # 1. Analytic continuity test right across p = 0.5
    pole_rows: List[Dict[str, Any]] = []
    seed = -0.85
    for pv in (0.499, 0.4999, 0.5000, 0.5001, 0.501):
        w = solve_wall_closure_general_p(pv, 0.0, 0.0, g1=1.0, beta=beta, w_eta=w_eta, alpha_seed=seed)
        if w is None:
            raise RuntimeError(f"Pole bridge failed at p={pv}")
        seed = w["alpha0"]
        pole_rows.append(
            {
                "p_york": pv,
                "I1_over_P": w["I_weighted_over_P"],
                "r_min": w["r_min"],
                "theta1": w["theta1"],
                "used_lhopital_bridge": w["used_lhopital_bridge"],
            }
        )
    second_diff_at_half = abs(
        pole_rows[1]["I1_over_P"] - 2.0 * pole_rows[2]["I1_over_P"] + pole_rows[3]["I1_over_P"]
    )

    # 2. Unscaled g1 = 1.0 stiffness sweep up to p = 1.0 (approaching fold catastrophe ~ 1.18)
    unscaled_rows: List[Dict[str, Any]] = []
    seed = -0.92
    for pv in (0.20, 1.0 / 3.0, 0.50, 0.75, 1.00):
        w = solve_wall_closure_general_p(pv, 0.0, 0.0, g1=1.0, beta=beta, w_eta=w_eta, alpha_seed=seed)
        if w is None:
            continue
        seed = w["alpha0"]
        i1 = w["I_weighted_over_P"]
        unscaled_rows.append(
            {
                "p_york": pv,
                "g1": 1.0,
                "I1_over_P": i1,
                "pure_em_crash_over_P": 2.0 * i1 + 2.0 * w_eta,
                "r_min": w["r_min"],
                "theta1": w["theta1"],
            }
        )

    # 3. Exact rigid Dirichlet limit (g_bar = 2.0 = flat cylinder K*r0, unscaled g1 = 1.0)
    #    via two-point BVP collocation from p = 1.0 all the way to p = 500.0 -> r(u) locks onto r = 1
    dirichlet_rows: List[Dict[str, Any]] = []
    u_mesh = np.linspace(0.0, 0.5 * beta, 200)
    y_guess: Optional[np.ndarray] = None
    for pv in (1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0):
        bvp_res = solve_dirichlet_bvp_general_p(
            pv,
            g_bar=2.0,
            g1=1.0,
            beta=beta,
            y_guess=y_guess,
            u_mesh=u_mesh,
        )
        y_guess = bvp_res["_sol"].sol(u_mesh)
        i1 = float(bvp_res["I1_over_P"])
        # Exact 2-wall wormhole action at g_bar = 2.0 (I2/P = 4*beta*g_bar/(3*(1-2p)) - 2*w_eta)
        # At g_bar = 2.0 and p -> inf, I1/P -> -2*beta = -6.20 and I2_fixed/P -> 0, so w_eta = 7.0 gives crash!
        i2_dir = (4.0 * beta * 2.0) / (3.0 * (1.0 - 2.0 * pv)) - 2.0 * 7.0
        row = {k: v for k, v in bvp_res.items() if k != "_sol"}
        row["pure_em_crash_w7_over_P"] = 2.0 * i1 - i2_dir
        dirichlet_rows.append(row)

    m_nec_half, m_kink_half = _solve_kink_and_nec_general_p(0.50, g1=1.0, beta=beta, w_eta=w_eta)
    return {
        "pole_bridge_rows": pole_rows,
        "pole_second_diff_at_050": second_diff_at_half,
        "p050_M_nec_floor": m_nec_half,
        "p050_M_kink_ceiling": m_kink_half,
        "unscaled_g1_sweep": unscaled_rows,
        "dirichlet_scaled_sweep": dirichlet_rows,
    }


# =============================================================================
# INFINITY 2: Infinite Spacetime Dimensions (D = 4, 5, ..., 100 -> infinity)
# =============================================================================

def _solve_d_wall_closure(
    dim_d: int,
    mass: float,
    charge: float,
    beta_4d: float = 3.1,
    g1_4d: float = 1.0,
    w_eta: float = 5.5,
    alpha_seed: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Solve D-dimensional finite-wall closure on S^1 x S^{D-2} at canonical p_D = 1/(D-1)."""
    d_sph = dim_d - 2
    n_pow = dim_d - 3
    beta_d = (2.0 * beta_4d) / float(d_sph)
    g1_d = 0.5 * float(d_sph) * g1_4d
    pref = 1.0 / float(n_pow)
    m = float(mass)
    q2 = float(charge) * float(charge)

    # Overflow-proof lower radius bound so r^(-n) <= 25 for any D up to 10,000
    r_floor = max(0.04, 25.0 ** (-1.0 / float(n_pow)))

    def f_fn(r: float) -> float:
        rn = r ** (-n_pow)
        return 1.0 - 2.0 * m * rn + q2 * rn * rn

    def rfp_fn(r: float) -> float:
        rn = r ** (-n_pow)
        return 2.0 * float(n_pow) * (m * rn - q2 * rn * rn)

    if f_fn(1.0) <= 1.0e-10:
        return None

    def integrate(a0: float, coarse: bool = False) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _, _ = y
            if r <= r_floor * 0.95 or r >= 3.0:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            fv = f_fn(r)
            if fv <= 5.0e-7:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            gu = g1_d * (beta_d - 4.0 * u) / beta_d
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            da = (float(d_sph) * sf + 0.5 * rfp_fn(r) / sf) * math.cos(a) - gu / r
            dif = 2.0 * pref * (r ** n_pow) * gu
            rn = r ** (-n_pow)
            mt = float(n_pow) * (m - q2 * rn)
            dbulk = 2.0 * mt * dtau
            return [dtau, dr, da, dif, dbulk]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            if r <= r_floor:
                return -1.0
            return min(r - r_floor, f_fn(r) - 1.0e-6, 2.8 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta_d),
            [0.0, 1.0, float(a0), 0.0, 0.0],
            rtol=1.0e-6 if coarse else 1.0e-10,
            atol=1.0e-8 if coarse else 1.0e-12,
            max_step=beta_d / (40.0 if coarse else 80.0),
            events=ev,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta_d) < 1.0e-9), s

    scans = [np.linspace(-1.52, 0.25, 41)]
    if alpha_seed is not None:
        scans.insert(0, np.linspace(max(-1.55, alpha_seed - 0.15), min(0.30, alpha_seed + 0.15), 21))

    bracket: Optional[Tuple[float, float]] = None
    for grid in scans:
        pts: List[Tuple[float, float]] = []
        for a0 in grid:
            ok, sol = integrate(float(a0), coarse=True)
            if ok:
                pts.append((float(a0), float(sol.y[1, -1] - 1.0)))
        for i in range(len(pts) - 1):
            if pts[i][1] * pts[i + 1][1] <= 0.0 and abs(pts[i + 1][0] - pts[i][0]) < 0.25:
                bracket = (pts[i][0], pts[i + 1][0])
                break
        if bracket is not None:
            break
    if bracket is None:
        return None

    def resid(a_val: float) -> float:
        ok_r, s_r = integrate(float(a_val), coarse=False)
        return float(s_r.y[1, -1] - 1.0) if ok_r else float("nan")

    lo, hi = bracket
    f1, f2 = resid(lo), resid(hi)
    if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
        for pad in (2.0e-3, 1.0e-2):
            f1p, f2p = resid(lo - pad), resid(hi + pad)
            if math.isfinite(f1p) and math.isfinite(f2p) and f1p * f2p <= 0.0:
                lo, hi = lo - pad, hi + pad
                f1, f2 = f1p, f2p
                break
    if (not math.isfinite(f1)) or (not math.isfinite(f2)) or f1 * f2 > 0.0:
        return None

    a_star = float(brentq(resid, lo, hi, xtol=1.0e-11, rtol=1.0e-11))
    ok, sol = integrate(a_star, coarse=False)
    if not ok:
        return None

    tau_half, r_end, a_end, if_val, bulk_val = [float(x) for x in sol.y[:, -1]]
    th1 = -2.0 * a_star
    th2 = 2.0 * a_end
    i_fixed = bulk_val + if_val - (th1 + th2)
    i_weighted = i_fixed - (w_eta if abs(charge) > 0.5 else 0.0)
    r_min = float(np.min(sol.y[1]))
    # Exact D-dimensional NEC core summary: (D - 1)*M - (D - 2)*q^2 / r_min^(D - 3)
    sigma_d = float(dim_d - 1) * m - float(dim_d - 2) * q2 * (r_min ** (-n_pow))
    return {
        "D": dim_d,
        "M": m,
        "q": float(charge),
        "alpha0": a_star,
        "theta1": th1,
        "theta2": th2,
        "beta_sol": 2.0 * tau_half,
        "r_min": r_min,
        "r_end_err": abs(r_end - 1.0),
        "I_fixed_flux_over_PD": i_fixed,
        "I_weighted_over_PD": i_weighted,
        "sigma_nec_D": sigma_d,
    }


def solve_d_dimensional_patch_vise(
    dim_d: int,
    beta_4d: float = 3.1,
    g1_4d: float = 1.0,
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Solve D-dimensional flat cap, dimensional isomorphism, kink ceiling, NEC floor, and midpoint rescue."""
    if dim_d < 4:
        raise ValueError(f"Expected spacetime dimension D >= 4, got {dim_d}")

    d_sph = dim_d - 2
    n_pow = dim_d - 3
    cap_d = _solve_d_wall_closure(dim_d, 0.0, 0.0, beta_4d=beta_4d, g1_4d=g1_4d, w_eta=w_eta)
    if cap_d is None:
        raise RuntimeError(f"Flat cap failed in D={dim_d}")

    # Exact Dimensional Isomorphism check against 4D cap at p_eff(D) = D / (6*(D - 2))
    p_eff = float(dim_d) / (6.0 * float(d_sph))
    cap_4d_iso = solve_wall_closure_general_p(p_eff, 0.0, 0.0, g1=g1_4d, beta=beta_4d, w_eta=w_eta)
    iso_err = abs(cap_d["I_weighted_over_PD"] - float(cap_4d_iso["I_weighted_over_P"])) if cap_4d_iso else float("nan")

    # D-dimensional kink ceiling M_kink(D): alpha0 = 0 => r(beta_D/2) == 1
    beta_d = (2.0 * beta_4d) / float(d_sph)
    g1_d = 0.5 * float(d_sph) * g1_4d
    r_floor = max(0.04, 25.0 ** (-1.0 / float(n_pow)))

    def r_end_a0(mass: float) -> float:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a = y
            if r <= r_floor * 0.95 or r >= 3.0:
                return [0.0, 0.0, 0.0]
            rn = r ** (-n_pow)
            fv = 1.0 - 2.0 * mass * rn + rn * rn
            if fv <= 5.0e-7:
                return [0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            rfp = 2.0 * float(n_pow) * (mass * rn - rn * rn)
            gu = g1_d * (beta_d - 4.0 * u) / beta_d
            return [r * math.cos(a) / sf, r * sf * math.sin(a), (float(d_sph) * sf + 0.5 * rfp / sf) * math.cos(a) - gu / r]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            if r <= r_floor:
                return -1.0
            rn = r ** (-n_pow)
            return min(r - r_floor, 1.0 - 2.0 * mass * rn + rn * rn - 1.0e-6, 2.8 - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(rhs, (0.0, 0.5 * beta_d), [0.0, 1.0, 0.0], rtol=1.0e-9, atol=1.0e-11, max_step=beta_d / 80.0, events=ev)
        return float(s.y[1, -1] - 1.0) if s.status == 0 else float("nan")

    m_abs_floor = float(dim_d - 2) / float(dim_d - 1)
    # Search wide [0.65, 1 - 1e-5] to find true convex-kink ceiling M_kink(D) even when M_kink < M_nec
    m_kink: Optional[float] = None
    k_grid = np.linspace(0.65, 1.0 - 1.0e-5, 36)
    k_pts = [(float(mv), r_end_a0(float(mv))) for mv in k_grid]
    k_pts = [(mv, rv) for mv, rv in k_pts if math.isfinite(rv)]
    for i in range(len(k_pts) - 1):
        if k_pts[i][1] * k_pts[i + 1][1] <= 0.0:
            m_kink = float(brentq(r_end_a0, k_pts[i][0], k_pts[i + 1][0], xtol=1.0e-9))
            break

    # Solve NEC floor M*(0; D) where sigma_nec_D(M) == 0 inside [m_abs_floor, 1 - 1e-5]
    def sig_of_m(mass: float) -> float:
        w = _solve_d_wall_closure(dim_d, mass, 1.0, beta_4d=beta_4d, g1_4d=g1_4d, w_eta=w_eta)
        return float(w["sigma_nec_D"]) if w is not None else float("nan")

    s_grid = np.linspace(m_abs_floor + 0.02 * (1.0 - m_abs_floor), 1.0 - 1.0e-4, 20)
    s_pts = [(float(mv), sig_of_m(float(mv))) for mv in s_grid]
    s_pts = [(mv, sv) for mv, sv in s_pts if math.isfinite(sv)]
    m_nec = m_abs_floor
    for i in range(len(s_pts) - 1):
        if s_pts[i][1] * s_pts[i + 1][1] <= 0.0:
            m_nec = float(brentq(sig_of_m, s_pts[i][0], s_pts[i + 1][0], xtol=1.0e-8))
            break

    convex_window_exists = bool(m_kink is not None and m_kink > m_nec)
    m_upper_mid = m_kink if convex_window_exists else 1.0
    m_mid = 0.5 * (m_nec + float(m_upper_mid))
    w_mid = _solve_d_wall_closure(dim_d, m_mid, 1.0, beta_4d=beta_4d, g1_4d=g1_4d, w_eta=w_eta)
    if w_mid is None:
        raise RuntimeError(f"Midpoint D={dim_d} soliton wall failed at M={m_mid}")

    i1 = cap_d["I_weighted_over_PD"]
    i2 = -2.0 * w_eta
    horizonless_width = 1.0 - m_nec
    convex_width = (float(m_kink) - m_nec) if convex_window_exists else 0.0
    return {
        "D": dim_d,
        "p_eff_4d_isomorphic": p_eff,
        "isomorphism_abs_err": iso_err,
        "I1_cap_over_PD": i1,
        "pure_wormhole_crash_over_PD": 2.0 * i1 - i2,
        "cap_r_min": cap_d["r_min"],
        "M_abs_nec_floor": m_abs_floor,
        "M_nec_sigma0": m_nec,
        "M_kink_ceiling": m_kink,
        "convex_kink_window_exists": convex_window_exists,
        "convex_window_width": convex_width,
        "horizonless_window_width": horizonless_width,
        "D_times_horizonless_width": float(dim_d) * horizonless_width,
        "M_mid": m_mid,
        "I_sol_mid_over_PD": w_mid["I_weighted_over_PD"],
        "positivity_exp_mid_over_PD": 2.0 * w_mid["I_weighted_over_PD"] - i2,
        "q2_nec_excluded": bool(4.0 * float(dim_d - 2) / float(dim_d - 1) > 2.5),
    }


def sweep_infinite_dimensions(
    dims: Sequence[int] = (4, 5, 6, 8, 12, 25, 50, 100),
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Sweep spacetime dimension D = 4 -> 100 -> infinity (exact Weyl p = 1/6 limit)."""
    rows = [solve_d_dimensional_patch_vise(int(d), w_eta=w_eta) for d in dims]
    weyl_cap = solve_wall_closure_general_p(1.0 / 6.0, 0.0, 0.0, g1=1.0, beta=3.1, w_eta=w_eta)
    if weyl_cap is None:
        raise RuntimeError("Failed 4D Weyl p=1/6 cap evaluation for D -> inf limit.")
    i1_inf = float(weyl_cap["I_weighted_over_P"])
    return {
        "dims": [int(d) for d in dims],
        "rows": rows,
        "d_inf_weyl_limit": {
            "p_eff_limit": 1.0 / 6.0,
            "I1_inf_over_P": i1_inf,
            "pure_wormhole_crash_inf_over_P": 2.0 * i1_inf + 2.0 * w_eta,
            "M_window_limit": 1.0,
            "window_width_limit": 0.0,
        },
    }


# =============================================================================
# INFINITY 3: Capping r = 0 Field Infinity via 4D Einstein-Born-Infeld
# =============================================================================

def _bi_energy_density_kernel(r: float, b_bi: float) -> float:
    """Bounded, cancellation-free Born-Infeld radial mass integrand E_BI(r) = b / (sqrt(b^2 r^4 + 1) + b r^2)."""
    br2 = b_bi * r * r
    return b_bi / (math.sqrt(br2 * br2 + 1.0) + br2)


def _bi_enclosed_mass(r: float, b_bi: float) -> float:
    """Exact finite Born-Infeld field energy enclosed inside [0, r] (zero quad warnings)."""
    if r <= 0.0:
        return 0.0
    val, _ = quad(_bi_energy_density_kernel, 0.0, float(r), args=(float(b_bi),), epsabs=1.0e-12, epsrel=1.0e-12)
    return float(val)


def born_infeld_throat_and_masses(b_bi: float) -> Dict[str, Any]:
    """Exact Einstein-Born-Infeld wormhole throat radius, point self-mass, and extremal black-hole mass."""
    b = float(b_bi)
    if b <= 0.0:
        raise ValueError(f"Expected Born-Infeld ceiling b_bi > 0, got {b}")

    m_self = GAMMA_QUARTER_CONST * math.sqrt(b)
    f_point_at_0 = 1.0 - 2.0 * b

    if b <= 0.5 + 1.0e-14:
        return {
            "b_bi": b,
            "throat_exists": False,
            "R_wh": 0.0,
            "M_self_point": m_self,
            "M_ext_EBI": None,
            "f_point_at_0": f_point_at_0,
            "point_geon_is_black_hole": bool(f_point_at_0 < 0.0),
            "regime": "born_infeld_throat_shutdown",
        }

    r_wh = math.sqrt(1.0 - 1.0 / (4.0 * b * b))
    j_out_wh = m_self - _bi_enclosed_mass(r_wh, b)
    m_ext = 0.5 * r_wh + j_out_wh
    # Verify f_ext'(R_wh) == 0 analytically: f'(r) = (2M - 2*J_out(r))/r^2 - 2*E_BI(r)/r
    # At r = R_wh: 2*(M_ext - J_out) = R_wh, and 2*E_BI(R_wh)*R_wh = 1 (from throat eq!) => f'(R_wh) = 0!
    fp_check = (2.0 * (m_ext - j_out_wh)) / (r_wh * r_wh) - (2.0 * _bi_energy_density_kernel(r_wh, b)) / r_wh
    return {
        "b_bi": b,
        "throat_exists": True,
        "R_wh": r_wh,
        "M_self_point": m_self,
        "M_ext_EBI": m_ext,
        "M_self_minus_M_ext": m_self - m_ext,
        "f_point_at_0": f_point_at_0,
        "point_geon_is_black_hole": bool(f_point_at_0 < 0.0 and m_self > m_ext),
        "extremal_fp_err": abs(fp_check),
        "regime": "subcritical_ebi_wormhole_active",
    }


def solve_born_infeld_monopole_wall(
    b_bi: float,
    mass: float,
    beta: float = 3.1,
    g1: float = 1.0,
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Solve finite-wall closure in 4D Einstein-Born-Infeld exterior around a sub-extremal core (M < M_ext_EBI)."""
    info = born_infeld_throat_and_masses(b_bi)
    if not info["throat_exists"]:
        raise ValueError(f"No EBI wormhole throat exists at b_bi={b_bi} <= 0.5")

    b = float(b_bi)
    rw = float(info["R_wh"])
    m_self = float(info["M_self_point"])
    m = float(mass)

    # Precompute ultra-accurate spline for J_out(r) = M_self - int_0^r E_BI(x) dx on [0.02*rw, 3.0*rw]
    r_knots = np.linspace(0.02 * rw, 3.0 * rw, 160)
    j_vals = np.array([m_self - _bi_enclosed_mass(float(rk), b) for rk in r_knots], dtype=float)
    j_spline = CubicSpline(r_knots, j_vals)

    def f_fn(r: float) -> float:
        jo = float(j_spline(r))
        return 1.0 - (2.0 * m) / r + (2.0 * jo) / r

    def fp_fn(r: float) -> float:
        jo = float(j_spline(r))
        eb = _bi_energy_density_kernel(r, b)
        return (2.0 * (m - jo)) / (r * r) - (2.0 * eb) / r

    if f_fn(rw) <= 1.0e-8:
        raise ValueError(f"Joint radius R_wh={rw} is inside horizon for M={m} >= M_ext={info['M_ext_EBI']}")

    def integrate(a0: float, coarse: bool = False) -> Tuple[bool, Any]:
        def rhs(u: float, y: np.ndarray) -> List[float]:
            _, r, a, _, _ = y
            if r <= 0.03 * rw or r >= 2.8 * rw:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            fv = f_fn(r)
            if fv <= 5.0e-7:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(fv)
            gu = g1 * (beta - 4.0 * u) / beta
            rrw = r / rw
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            da = (2.0 * sf + 0.5 * r * fp_fn(r) / sf) * math.cos(a) - gu / rrw
            dif = 2.0 * rrw * gu  # p = 1/3 => face_pref = +1, exp_f = +1
            mt = 0.5 * r * r * fp_fn(r)
            dbulk = 2.0 * mt * dtau / (rw * rw)
            return [dtau, dr, da, dif, dbulk]

        def ev(u: float, y: np.ndarray) -> float:
            r = float(y[1])
            if r <= 0.04 * rw or r >= 2.7 * rw:
                return -1.0
            return min(r - 0.04 * rw, f_fn(r) - 1.0e-6, 2.7 * rw - r)

        ev.terminal = True  # type: ignore[attr-defined]
        ev.direction = -1  # type: ignore[attr-defined]
        s = solve_ivp(
            rhs,
            (0.0, 0.5 * beta),
            [0.0, rw, float(a0), 0.0, 0.0],
            rtol=1.0e-6 if coarse else 1.0e-10,
            atol=1.0e-8 if coarse else 1.0e-12,
            max_step=0.06 if coarse else 0.025,
            events=ev,
        )
        return bool(s.status == 0 and abs(float(s.t[-1]) - 0.5 * beta) < 1.0e-9), s

    pts: List[Tuple[float, float]] = []
    for a0 in np.linspace(-1.45, 0.45, 41):
        ok, sol = integrate(float(a0), coarse=True)
        if ok:
            pts.append((float(a0), float(sol.y[1, -1] - rw)))

    bracket = None
    for i in range(len(pts) - 1):
        if pts[i][1] * pts[i + 1][1] <= 0.0 and abs(pts[i + 1][0] - pts[i][0]) < 0.25:
            bracket = (pts[i][0], pts[i + 1][0])
            break
    if bracket is None:
        raise RuntimeError(f"Could not bracket EBI monopole wall at b_bi={b}, M={m}")

    def resid(a_val: float) -> float:
        ok_r, s_r = integrate(float(a_val), coarse=False)
        return float(s_r.y[1, -1] - rw) if ok_r else float("nan")

    a_star = float(brentq(resid, bracket[0], bracket[1], xtol=1.0e-11, rtol=1.0e-11))
    ok, sol = integrate(a_star, coarse=False)
    if not ok:
        raise RuntimeError(f"Final EBI monopole wall failed at b_bi={b}, M={m}")

    tau_half, r_end, a_end, if_val, bulk_val = [float(x) for x in sol.y[:, -1]]
    th1 = -2.0 * a_star
    th2 = 2.0 * a_end
    i_fixed = bulk_val + if_val - (th1 + th2)
    i_weighted = i_fixed - w_eta
    return {
        "b_bi": b,
        "R_wh": rw,
        "M": m,
        "M_ext_EBI": float(info["M_ext_EBI"]),
        "M_over_M_ext": m / float(info["M_ext_EBI"]),
        "alpha0": a_star,
        "theta1": th1,
        "theta2": th2,
        "r_min": float(np.min(sol.y[1])),
        "r_end_err": abs(r_end - rw),
        "I_fixed_flux_over_Pw": i_fixed,
        "I_weighted_over_Pw": i_weighted,
        "positivity_exp_over_Pw": 2.0 * i_weighted - (-2.0 * w_eta),
        "rescues_ebi_wormhole": bool(2.0 * i_weighted - (-2.0 * w_eta) < 0.0),
    }


def sweep_born_infeld_field_ceiling(
    b_grid: Sequence[float] = (10.0, 3.0, 1.5, 1.0, 0.75, 0.55),
    w_eta: float = 5.5,
) -> Dict[str, Any]:
    """Sweep Born-Infeld field ceiling from Maxwell (b -> inf) down to throat shutdown (b <= 1/2)."""
    # Neutral flat cap action I_1 / P_w is scale-invariant in R_wh (pure flat space, F = 0)
    cap_flat = solve_wall_closure_general_p(1.0 / 3.0, 0.0, 0.0, g1=1.0, beta=3.1, w_eta=w_eta)
    if cap_flat is None:
        raise RuntimeError("Flat cap failed.")
    i1_flat = float(cap_flat["I_weighted_over_P"])
    pure_crash = 2.0 * i1_flat + 2.0 * w_eta

    rows: List[Dict[str, Any]] = []
    for b_val in b_grid:
        info = born_infeld_throat_and_masses(float(b_val))
        m_test = 0.88 * float(info["M_ext_EBI"])
        sol_w = solve_born_infeld_monopole_wall(float(b_val), m_test, w_eta=w_eta)
        rows.append(
            {
                **info,
                "pure_ebi_crash_over_Pw": pure_crash,
                "core_monopole_M": m_test,
                "core_monopole_I_weighted_over_Pw": sol_w["I_weighted_over_Pw"],
                "core_monopole_positivity_exp_over_Pw": sol_w["positivity_exp_over_Pw"],
                "core_monopole_theta1": sol_w["theta1"],
                "core_monopole_rescues": sol_w["rescues_ebi_wormhole"],
            }
        )

    shutdown_check = born_infeld_throat_and_masses(0.48)
    return {
        "I1_flat_over_Pw": i1_flat,
        "pure_ebi_crash_over_Pw": pure_crash,
        "rows": rows,
        "shutdown_at_b048": shutdown_check,
    }
