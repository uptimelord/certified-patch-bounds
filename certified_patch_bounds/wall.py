"""Finite-patch S^1 x S^2 boundary mechanics and Euclidean saddle solvers (v0.2).

Implements exact 4D Euclidean Einstein-Maxwell-Lambda (RNdS) boundary-value ODEs
strictly on finite observer walls (r(0) = r(beta/2) = R_w(lambda), never evaluating
r = 0 on the left-hand side), reproducing Herderschee & Remmen (arXiv:2612.02568)
at lambda = 0 and extending cleanly to positive dark energy lambda = Lambda * r_0^2
in [0, 1/4], neutral Schwarzschild-de Sitter bolts, and genus-0 n-boundary
Bertotti-Robinson-de Sitter wormhole actions via Gauss-Bonnet.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

LAMBDA_NARIAI_MAX = 0.25


@dataclass(frozen=True)
class WallConfig:
    """Finite S^1 x S^2 observer-bubble wall specification (in r_0 = 1 units)."""

    r0: float = 1.0
    beta: float = 3.1
    g1: float = 1.0
    g_bar: float = 0.0
    p_york: float = 1.0 / 3.0
    w_eta: float = 5.5
    P_coupling: float = 25.0
    lambda_ds: float = 0.0

    def g_profile(self, u: float) -> float:
        """Piecewise-linear continuous curvature profile on ket face u in [0, beta/2]."""
        return self.g_bar + self.g1 * (self.beta - 4.0 * u) / self.beta

    def face_prefactor(self) -> float:
        """Coefficient -(1 - 6p)/(3(1 - 2p)) multiplying the face integral."""
        denom = 3.0 * (1.0 - 2.0 * self.p_york)
        if abs(denom) < 1.0e-12:
            raise ValueError("p_york = 1/2 is singular for conformal-York boundary action.")
        return -(1.0 - 6.0 * self.p_york) / denom

    def joint_radius(self) -> float:
        """Unit-charge cold extremal magnetic horizon radius R_w(lambda_ds) setting the joints."""
        lam = float(self.lambda_ds)
        if lam < 0.0:
            raise ValueError(f"Expected lambda_ds >= 0 (de Sitter/flat), got {lam}")
        if lam > LAMBDA_NARIAI_MAX:
            raise ValueError(
                f"Ultracold Nariai breakdown: lambda_ds={lam:.6f} > 0.25 has no real sub-horizon magnetic throat."
            )
        if lam == 0.0:
            return float(self.r0)
        disc = max(0.0, 1.0 - 4.0 * lam)
        rw_dimless = math.sqrt((1.0 - math.sqrt(disc)) / (2.0 * lam))
        return float(self.r0) * rw_dimless

    def cold_extremal_mass(self, charge: float = 1.0) -> float:
        """Cold extremal RNdS magnetic black-hole mass M_ext(lambda_ds, charge)."""
        q = abs(float(charge))
        lam = float(self.lambda_ds)
        if lam < 0.0:
            raise ValueError(f"Expected lambda_ds >= 0, got {lam}")
        if q == 0.0:
            return 0.0
        if 4.0 * lam * q * q > 1.0 + 1.0e-15:
            raise ValueError(
                f"Ultracold Nariai breakdown: 4*lambda_ds*q^2 = {4.0*lam*q*q:.6f} > 1."
            )
        if lam == 0.0:
            return float(self.r0) * q
        disc = max(0.0, 1.0 - 4.0 * lam * q * q)
        re = math.sqrt((1.0 - math.sqrt(disc)) / (2.0 * lam))
        return float(self.r0) * (q * q / re + (lam / 3.0) * (re ** 3))


def integrate_ket_wall(
    alpha0: float,
    mass: float,
    charge: float,
    cfg: WallConfig = WallConfig(),
    n_samples: int = 80,
    coarse: bool = False,
    dense_output: bool = False,
    bolt_rh: Optional[float] = None,
) -> Tuple[bool, Any]:
    """Integrate ket wall J on u in [0, beta/2] starting strictly at r(0) = R_w(lambda_ds).

    State vector y = [tau, r, alpha, I_F_over_Pw, I_bulk_over_Pw].
    All actions are normalized by P_wall = R_w^2 * P_0 = 4*pi*R_w^2 / (8*pi*G).
    """
    r0 = float(cfg.r0)
    rw = cfg.joint_radius()
    lam = float(cfg.lambda_ds) / (r0 * r0)
    q2 = float(charge) * float(charge) * (r0 * r0)
    m_val = float(mass) * r0
    p_york = float(cfg.p_york)
    face_pref = cfg.face_prefactor()
    exp_a = 1.0 - 6.0 * p_york
    exp_f = 3.0 - 6.0 * p_york

    def f_fn(r: float) -> float:
        return 1.0 - (2.0 * m_val) / r + q2 / (r * r) - (lam / 3.0) * (r * r)

    def fp_fn(r: float) -> float:
        return (2.0 * m_val) / (r * r) - (2.0 * q2) / (r * r * r) - (2.0 * lam / 3.0) * r

    if f_fn(rw) <= 1.0e-10:
        return False, None

    r_floor = (float(bolt_rh) + 1.0e-5) if bolt_rh is not None else (0.03 * rw)
    r_ceil = 4.0 * rw
    rh3 = (float(bolt_rh) ** 3) if bolt_rh is not None else 0.0

    def event_bad(u: float, y: np.ndarray) -> float:
        r = float(y[1])
        if r <= r_floor:
            return -1.0
        return min(r - r_floor, f_fn(r) - 1.0e-6, r_ceil - r)

    event_bad.terminal = True  # type: ignore[attr-defined]
    event_bad.direction = -1  # type: ignore[attr-defined]

    def rhs(u: float, y: np.ndarray) -> List[float]:
        _, r, alpha, _, _ = y
        fv = f_fn(r)
        if fv <= 5.0e-7 or r <= 0.02 * rw:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        sf = math.sqrt(fv)
        gu = cfg.g_profile(u)
        rrw = r / rw
        dtau = r * math.cos(alpha) / sf
        dr = r * sf * math.sin(alpha)
        dalpha = (2.0 * sf + 0.5 * r * fp_fn(r) / sf) * math.cos(alpha) - (rrw ** exp_a) * gu
        # Ket + bra symmetry doubles the integral over [0, beta/2]
        dif = 2.0 * face_pref * (rrw ** exp_f) * gu
        if bolt_rh is not None:
            # Smooth Schwarzschild-de Sitter bolt volume term (vanishes identically at lam == 0)
            mt = -(lam / 3.0) * (r * r * r - rh3)
        else:
            # Exact Tolman-Komar mass m_T(r) = (1/2) r^2 f'(r) = M - q^2/r - (lam/3)*r^3
            mt = m_val - q2 / r - (lam / 3.0) * (r * r * r)
        dbulk = 2.0 * mt * dtau / (rw * rw)
        return [dtau, dr, dalpha, dif, dbulk]

    t_eval = np.linspace(0.0, 0.5 * cfg.beta, n_samples) if (not coarse and n_samples > 2) else None
    sol = solve_ivp(
        rhs,
        (0.0, 0.5 * cfg.beta),
        [0.0, rw, float(alpha0), 0.0, 0.0],
        rtol=1.0e-6 if coarse else 1.0e-10,
        atol=1.0e-8 if coarse else 1.0e-12,
        max_step=0.25 if coarse else 0.08,
        events=event_bad,
        t_eval=t_eval,
        dense_output=bool(dense_output),
    )
    ok = bool(sol.success and abs(sol.t[-1] - 0.5 * cfg.beta) < 1.0e-8)
    if ok and t_eval is not None:
        ok = bool(len(sol.t) == n_samples)
    return ok, sol


def solve_wall_closure(
    mass: float,
    charge: float,
    cfg: WallConfig = WallConfig(),
    n_samples: int = 80,
) -> Dict[str, Any]:
    """Solve wall closure F_wall(alpha_0) = r(beta/2) - R_w(lambda_ds) = 0 for a static exterior."""
    rw = cfg.joint_radius()
    fast_neg = np.array([2.0e-4, 0.0, -1.0e-4, -0.02, -0.10, -0.30, -0.60, -0.95, -1.25, -1.52])
    dense_neg = np.concatenate(
        [
            np.array([2.0e-4, 0.0]),
            -np.geomspace(1.0e-4, 0.12, 10),
            np.linspace(-0.15, -1.52, 20),
        ]
    )
    pos_grid = np.array([0.0, 2.0e-4, 0.004, 0.02, 0.08, 0.2, 0.4, 0.6, 0.85, 1.1, 1.35])

    def resid_coarse(a0: float) -> float:
        ok, sol = integrate_ket_wall(a0, mass, charge, cfg=cfg, n_samples=2, coarse=True, dense_output=False)
        if not ok:
            return math.nan
        return float(sol.y[1, -1] - rw)

    def resid_fine(a0: float) -> float:
        ok, sol = integrate_ket_wall(a0, mass, charge, cfg=cfg, n_samples=2, coarse=False, dense_output=False)
        if not ok:
            return math.nan
        return float(sol.y[1, -1] - rw)

    def _find_bracket(grid_arr: np.ndarray) -> Optional[Tuple[float, float]]:
        prev_a: Optional[float] = None
        prev_v: Optional[float] = None
        for a in grid_arr:
            vv = resid_coarse(float(a))
            if prev_v is not None and math.isfinite(prev_v) and math.isfinite(vv) and prev_v * vv <= 0.0:
                return (float(min(prev_a, a)), float(max(prev_a, a)))  # type: ignore[arg-type]
            prev_a, prev_v = float(a), vv
        return None

    bracket = _find_bracket(fast_neg)
    if bracket is None:
        bracket = _find_bracket(dense_neg)
    if bracket is None:
        bracket = _find_bracket(pos_grid)

    if bracket is None:
        raise RuntimeError(
            f"No wall closure bracket found for M={mass}, q={charge}, beta={cfg.beta}, g1={cfg.g1}, lam={cfg.lambda_ds}"
        )

    lo, hi = bracket[0], bracket[1]
    flo, fhi = resid_fine(lo), resid_fine(hi)
    if (not math.isfinite(flo)) or (not math.isfinite(fhi)) or (flo * fhi > 0.0):
        # Coarse vs fine tolerance can flip sign if root sits right on a grid point (e.g. alpha0 = 0 at M_kink)
        for pad in (2.0e-3, 1.0e-2, 4.0e-2):
            lo_t, hi_t = lo - pad, hi + pad
            f1, f2 = resid_fine(lo_t), resid_fine(hi_t)
            if math.isfinite(f1) and math.isfinite(f2) and f1 * f2 <= 0.0:
                lo, hi = lo_t, hi_t
                break

    a0_star = float(brentq(resid_fine, lo, hi, xtol=1.0e-11, rtol=1.0e-11))
    ok, sol = integrate_ket_wall(a0_star, mass, charge, cfg=cfg, n_samples=n_samples, coarse=False, dense_output=True)
    if not ok:
        raise RuntimeError(f"Final wall integration failed at alpha0={a0_star}")

    tau_half, r_end, a_end, if_val, bulk_val = [float(x) for x in sol.y[:, -1]]
    th1 = -2.0 * a0_star
    th2 = 2.0 * a_end
    beta_sol = 2.0 * tau_half

    # Continuous exact r_min from dense output (dr/du == 0) independent of n_samples
    idx_min = int(np.argmin(sol.y[1]))
    if 0 < idx_min < len(sol.t) - 1 and sol.sol is not None:
        u_lo, u_hi = float(sol.t[idx_min - 1]), float(sol.t[idx_min + 1])
        a_lo = float(sol.sol(u_lo)[2])
        a_hi = float(sol.sol(u_hi)[2])
        if a_lo * a_hi <= 0.0:
            u_star = float(brentq(lambda uu: float(sol.sol(uu)[2]), u_lo, u_hi, xtol=1.0e-12))
            r_min = float(sol.sol(u_star)[1])
        else:
            r_min = float(sol.y[1, idx_min])
    else:
        r_min = float(sol.y[1, idx_min])

    i_fixed_flux = bulk_val + if_val - (th1 + th2)
    i_weighted = i_fixed_flux - (cfg.w_eta if abs(charge) > 0.5 else 0.0)

    # Exact NEC-saturated grazing center summary (lambda cancels identically in m_T + 2*m_tot):
    #   sigma_grazing = 3*M - 2*q^2 / r_min
    q2 = float(charge) * float(charge)
    sigma_grazing = 3.0 * float(mass) - (2.0 * q2) / r_min

    return {
        "M": float(mass),
        "q": float(charge),
        "beta": float(cfg.beta),
        "g1": float(cfg.g1),
        "g_bar": float(cfg.g_bar),
        "w_eta": float(cfg.w_eta),
        "lambda_ds": float(cfg.lambda_ds),
        "R_wall": rw,
        "alpha0": a0_star,
        "alpha_end": a_end,
        "theta1": th1,
        "theta2": th2,
        "beta_sol": beta_sol,
        "r_min": r_min,
        "r_max": float(np.max(sol.y[1])),
        "r_end_err": abs(r_end - rw),
        "I_F_over_P": if_val,
        "I_bulk_over_P": bulk_val,
        "I_fixed_flux_over_P": i_fixed_flux,
        "I_weighted_over_P": i_weighted,
        "sigma_grazing": sigma_grazing,
        "u_grid": [round(float(x), 5) for x in sol.t],
        "tau_grid": [round(float(x), 5) for x in sol.y[0]],
        "r_grid": [round(float(x), 5) for x in sol.y[1]],
    }


def solve_neutral_bolt(
    cfg: WallConfig = WallConfig(),
    cap_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Solve for the smooth Euclidean Schwarzschild(-de Sitter) neutral bolt filling W_0.

    Parameterized by horizon radius r_h where M_BH = (1/2) r_h (1 - (lam/3) r_h^2)
    and smooth Euclidean period beta_BH = 4*pi*r_h / (1 - lam*r_h^2).
    """
    r0 = float(cfg.r0)
    rw = cfg.joint_radius()
    lam = float(cfg.lambda_ds) / (r0 * r0)
    if cap_res is None:
        cap_res = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=40)
    a0_guess = float(cap_res["alpha0"])

    def bolt_res(v: np.ndarray) -> List[float]:
        rh, a0 = float(v[0]), float(v[1])
        if rh <= 0.01 * rw or rh >= 0.88 * rw or (1.0 - lam * rh * rh) <= 0.05:
            return [10.0, 10.0]
        mb = 0.5 * rh * (1.0 - (lam / 3.0) * rh * rh)
        beta_bh = (4.0 * math.pi * rh) / (1.0 - lam * rh * rh)
        ok, sol = integrate_ket_wall(a0, mb, 0.0, cfg=cfg, n_samples=18, bolt_rh=rh)
        if not ok:
            return [10.0, 10.0]
        return [float(sol.y[1, -1] - rw), float(2.0 * sol.y[0, -1] - beta_bh)]

    best: Optional[Dict[str, Any]] = None
    for rh_seed in (0.12 * rw, 0.16 * rw, 0.24 * rw, 0.32 * rw):
        sol_b = root(bolt_res, [rh_seed, a0_guess], tol=1.0e-12)
        if not sol_b.success:
            continue
        res_norm = float(np.linalg.norm(bolt_res(sol_b.x)))
        if res_norm > 1.0e-7:
            continue
        rh_b, a0b = float(sol_b.x[0]), float(sol_b.x[1])
        mb = 0.5 * rh_b * (1.0 - (lam / 3.0) * rh_b * rh_b)
        ok, sol = integrate_ket_wall(a0b, mb, 0.0, cfg=cfg, n_samples=60, bolt_rh=rh_b)
        if not ok:
            continue
        th1 = -2.0 * a0b
        th2 = 2.0 * float(sol.y[2, -1])
        if_val = float(sol.y[3, -1])
        bulk_val = float(sol.y[4, -1])
        i_bolt = bulk_val + if_val - (th1 + th2)
        cand = {
            "M_bolt": mb,
            "r_horizon_bolt": rh_b,
            "alpha0_bolt": a0b,
            "theta1": th1,
            "theta2": th2,
            "I_F_over_P": if_val,
            "I_bulk_over_P": bulk_val,
            "I_bolt_over_P": i_bolt,
            "I1_over_P": float(cap_res["I_weighted_over_P"]),
            "bolt_margin_over_P": i_bolt - float(cap_res["I_weighted_over_P"]),
            "residual_norm": res_norm,
        }
        if best is None or cand["I_bolt_over_P"] < best["I_bolt_over_P"]:
            best = cand

    if best is None:
        raise RuntimeError(
            f"Failed to converge neutral SdS bolt for beta={cfg.beta}, g1={cfg.g1}, lam={cfg.lambda_ds}"
        )
    return best


def wormhole_action_over_p(n_walls: int, cfg: WallConfig = WallConfig()) -> float:
    """Exact genus-0 n-boundary Euclidean Bertotti-Robinson(-de Sitter) wormhole action I_n / P_wall.

    For any lambda_ds in [0, 1/4) and joint radius R_w(lambda_ds), the 2D hyperbolic
    factor Sigma_n has constant negative curvature K_Sigma = -sqrt(1 - 4*lambda_ds)/R_w^4.
    Gauss-Bonnet cancels int_{Sigma_n} K_Sigma dA identically between the bulk (EH + Lambda + Maxwell)
    term and the Hayward joint term, leaving an exact affine function of n >= 2 per P_wall = R_w^2 * P_0:

        I_n / P_wall = 2*pi*(n - 2) + (2*n*beta*g_bar) / (3*(1 - 2*p_york)) - n*w_eta
    """
    if n_walls < 2:
        raise ValueError(f"Connected wormhole requires n_walls >= 2, got {n_walls}")
    # Validate lambda_ds <= 0.25 (raises ValueError above Ultracold Nariai ceiling)
    _ = cfg.joint_radius()
    denom = 3.0 * (1.0 - 2.0 * cfg.p_york)
    if abs(denom) < 1.0e-12:
        raise ValueError("p_york = 1/2 is singular.")
    return (
        2.0 * math.pi * float(n_walls - 2)
        + (2.0 * float(n_walls) * cfg.beta * cfg.g_bar) / denom
        - float(n_walls) * cfg.w_eta
    )


def verify_thermodynamic_identity(
    mass: float = 0.85,
    charge: float = 1.0,
    cfg: WallConfig = WallConfig(),
    dm: float = 1.0e-5,
) -> Dict[str, float]:
    """Verify exact conjugate identity d(I_sol/P_wall)/dM == 2 * beta_sol / R_w^2."""
    rw = cfg.joint_radius()
    w_p = solve_wall_closure(mass + dm, charge, cfg=cfg, n_samples=35)
    w_m = solve_wall_closure(mass - dm, charge, cfg=cfg, n_samples=35)
    w_0 = solve_wall_closure(mass, charge, cfg=cfg, n_samples=35)
    di_dm = (w_p["I_weighted_over_P"] - w_m["I_weighted_over_P"]) / (2.0 * dm)
    expected = 2.0 * w_0["beta_sol"] / (rw * rw)
    return {
        "M": float(mass),
        "lambda_ds": float(cfg.lambda_ds),
        "R_wall": rw,
        "dI_over_P_dM": di_dm,
        "two_beta_sol": expected,
        "abs_err": abs(di_dm - expected),
    }
