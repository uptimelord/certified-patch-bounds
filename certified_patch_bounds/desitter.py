"""Positive dark energy (Lambda > 0) Reissner-Nordstrom-de Sitter finite-patch holography.

Computes exact RNdS cold extremal horizons, Bertotti-Robinson-de Sitter wormhole actions
with Gauss-Bonnet curvature cancellation across lambda = Lambda * r_0^2 in [0, 1/4),
the exact algebraic theorem sigma_ext^+(lambda) == R_w(lambda), the Ultracold Nariai
ceiling lambda_max = 1/4 (yielding the de Sitter magnetic gauge-coupling floor
e > 2*sqrt(pi*Lambda)/M_Pl), and full self-certified de Sitter bubble vises.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

from .core_inversion import solve_mass_for_target_sigma
from .gram_certificates import emit_patch_certificate, verify_patch_certificate
from .mode_stability import certify_saddle_stability, solve_kink_stability_ceiling
from .wall import (
    LAMBDA_NARIAI_MAX,
    WallConfig,
    solve_neutral_bolt,
    solve_wall_closure,
    verify_thermodynamic_identity,
    wormhole_action_over_p,
)


def cold_extremal_horizon(lambda_ds: float, charge: float = 1.0) -> Dict[str, float]:
    """Compute exact cold extremal RNdS horizon radius R_w, mass M_ext, throat curvature, and sigma_ext."""
    lam = float(lambda_ds)
    q = abs(float(charge))
    if lam < 0.0:
        raise ValueError(f"Expected lambda_ds >= 0, got {lam}")
    if q <= 0.0:
        raise ValueError("Require nonzero magnetic charge q > 0 for cold extremal horizon.")
    if 4.0 * lam * q * q > 1.0 + 1.0e-15:
        raise ValueError(
            f"Ultracold Nariai breakdown: lambda_ds={lam:.6f} exceeds 1/(4*q^2)={0.25/(q*q):.6f}."
        )
    if lam == 0.0:
        rw = q
        m_ext = q
        k_sigma = -1.0 / (q ** 4)
    else:
        disc = max(0.0, 1.0 - 4.0 * lam * q * q)
        rw = math.sqrt((1.0 - math.sqrt(disc)) / (2.0 * lam))
        m_ext = (q * q) / rw + (lam / 3.0) * (rw ** 3)
        k_sigma = -math.sqrt(disc) / (rw ** 4)

    sigma_formula = 3.0 * m_ext - (2.0 * q * q) / rw
    sigma_analytic = rw  # Exact algebraic theorem for q = 1 (general q: q^2/rw + lam*rw^3 == rw when lam*rw^4 = rw^2 - q^2!)
    return {
        "lambda_ds": lam,
        "charge": q,
        "R_wall": rw,
        "M_ext": m_ext,
        "K_sigma": k_sigma,
        "sigma_ext_formula": sigma_formula,
        "sigma_ext_analytic": sigma_analytic,
        "identity_abs_err": abs(sigma_formula - sigma_analytic),
    }


def nariai_gauge_coupling_floor(lambda_planck: float) -> Dict[str, float]:
    """Exact de Sitter magnetic gauge-coupling lower bound from sub-Nariai condition lambda < 1/4.

    Since r_0 = sqrt(pi)/(e * M_Pl), requiring lambda = Lambda * r_0^2 = pi*Lambda/(e^2 M_Pl^2) < 1/4
    implies e > 2*sqrt(pi * Lambda) / M_Pl, equivalently alpha_EM = e^2/(4*pi) > Lambda / M_Pl^2.
    """
    lp = float(lambda_planck)
    if lp <= 0.0:
        raise ValueError(f"Expected positive Lambda / M_Pl^2, got {lp}")
    e_min = 2.0 * math.sqrt(math.pi * lp)
    alpha_em_min = (e_min * e_min) / (4.0 * math.pi)
    return {
        "lambda_over_Mpl2": lp,
        "e_min_nariai": e_min,
        "alpha_em_min": alpha_em_min,
        "alpha_identity_err": abs(alpha_em_min - lp),
    }


def solve_desitter_patch_vise(
    lambda_ds: float,
    beta: float = 3.1,
    g1: float = 1.0,
    w_eta: float = 5.5,
    p_coupling: float = 25.0,
) -> Dict[str, Any]:
    """Solve full RNdS finite-patch vise and emit verified 260-digit certificate at midpoint monopole."""
    cfg = WallConfig(beta=beta, g1=g1, g_bar=0.0, w_eta=w_eta, P_coupling=p_coupling, lambda_ds=float(lambda_ds))
    hor = cold_extremal_horizon(lambda_ds, charge=1.0)
    rw = hor["R_wall"]
    m_ext = hor["M_ext"]

    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=60)
    bolt = solve_neutral_bolt(cfg=cfg, cap_res=cap)
    i1 = float(cap["I_weighted_over_P"])
    whs = [wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    i2, i3 = whs[0], whs[1]
    pure_crash = 2.0 * i1 - i2
    pants_supp = (i1 + i3) - 2.0 * i2

    kink = solve_kink_stability_ceiling(cfg=cfg, charge=1.0)
    m_kink = float(kink["M_kink"])
    sig_stab = float(kink["sigma_kink_ceiling"])

    sol0 = solve_mass_for_target_sigma(0.0, cfg=cfg, charge=1.0, m_stab_ceiling=m_kink)
    if sol0 is None:
        raise RuntimeError(f"Failed RHS=0 solve at lambda_ds={lambda_ds}")
    m_min = float(sol0["M_crit"])

    m_mid = 0.5 * (m_min + m_kink)
    w_mid = solve_wall_closure(m_mid, 1.0, cfg=cfg, n_samples=60)
    thermo = verify_thermodynamic_identity(mass=m_mid, charge=1.0, cfg=cfg)
    stab = certify_saddle_stability(mass=m_mid, charge=1.0, cfg=cfg, n_grid=45)

    cert = emit_patch_certificate(
        model_id=f"desitter_lam_{lambda_ds:.3f}",
        description=f"4D RNdS finite-patch monopole at lambda_ds={lambda_ds:.3f}, M={m_mid:.4f}.",
        wall_params={
            "beta": beta,
            "g1": g1,
            "w_eta": w_eta,
            "lambda_ds": float(lambda_ds),
            "R_wall": rw,
            "I1_over_P": i1,
            "bolt_margin_over_P": float(bolt["bolt_margin_over_P"]),
        },
        p_coupling=p_coupling,
        log_kappa_over_p=[-float(w_mid["I_weighted_over_P"])] + [-x for x in whs],
        vacuum_stable=True,
        core_fits=True,
        mode_stable=bool(stab["mode_stable"]),
        extra_diagnostics={
            "M_mid": m_mid,
            "M_ext": m_ext,
            "M_kink": m_kink,
            "theta1_kink": stab["theta1"],
            "min_eig_wick_hessian": stab["min_eig_wick_hessian"],
            "positivity_exp_over_P": 2.0 * float(w_mid["I_weighted_over_P"]) - i2,
        },
    )
    verify_patch_certificate(cert)

    return {
        "lambda_ds": float(lambda_ds),
        "R_wall": rw,
        "K_sigma": hor["K_sigma"],
        "M_ext": m_ext,
        "I1_over_P": i1,
        "I_bolt_over_P": float(bolt["I_bolt_over_P"]),
        "bolt_M": float(bolt["M_bolt"]),
        "bolt_rh": float(bolt["r_horizon_bolt"]),
        "bolt_margin_over_P": float(bolt["bolt_margin_over_P"]),
        "pure_em_ds_crash_over_P": pure_crash,
        "pair_of_pants_suppression_over_P": pants_supp,
        "M_min_sigma0": m_min,
        "M_kink": m_kink,
        "M_kink_over_M_ext": m_kink / m_ext,
        "sigma_stab_ceiling": sig_stab,
        "sigma_ext_ceiling": hor["sigma_ext_formula"],
        "sigma_ext_identity_err": hor["identity_abs_err"],
        "M_mid": m_mid,
        "I_sol_mid_over_P": float(w_mid["I_weighted_over_P"]),
        "positivity_exp_mid_over_P": 2.0 * float(w_mid["I_weighted_over_P"]) - i2,
        "thermo_abs_err": float(thermo["abs_err"]),
        "stability_report": stab,
        "certificate_status": cert["status"],
        "certificate_sha256": cert["sha256"],
    }


def run_desitter_sweep(
    lambdas: Sequence[float] = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.23, 0.245),
    beta: float = 3.1,
    g1: float = 1.0,
    w_eta: float = 5.5,
    p_coupling: float = 25.0,
) -> Dict[str, Any]:
    """Sweep positive dark energy lambda_ds in [0, 0.245] and verify Ultracold Nariai breakdown."""
    rows: List[Dict[str, Any]] = []
    for lam in lambdas:
        rows.append(
            solve_desitter_patch_vise(
                float(lam), beta=beta, g1=g1, w_eta=w_eta, p_coupling=p_coupling
            )
        )

    # Verify Ultracold Nariai breakdown above lambda_ds = 0.25
    nariai_blocked = False
    nariai_msg = ""
    try:
        _ = WallConfig(lambda_ds=0.26).joint_radius()
    except ValueError as exc:
        nariai_blocked = True
        nariai_msg = str(exc)

    return {
        "lambda_nariai_max": LAMBDA_NARIAI_MAX,
        "R_wall_nariai": math.sqrt(2.0),
        "M_ext_nariai": 2.0 * math.sqrt(2.0) / 3.0,
        "nariai_breakdown_test_lam026_blocked": nariai_blocked,
        "nariai_breakdown_message": nariai_msg,
        "observational_reference_floor": nariai_gauge_coupling_floor(1.0e-120),
        "sweep_rows": rows,
    }
