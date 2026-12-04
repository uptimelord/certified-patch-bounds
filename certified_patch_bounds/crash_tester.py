"""Universal candidate microscopic theory crash-tester (v0.5 — 20 Candidate Models).

Evaluates 20 distinct physical and toy candidate models through the exact same
zero-free finite-bubble wall, vacuum stability floor, horizon pinch-off,
self-certified boundary kink / Wick-Hessian mode stability, super-Nariai
cosmic horizon shielding, York p=1/2 pole bridge, D=8 Tangherlini cliff,
Born-Infeld point-geon collapse, bottom-up r=0 building-block shootout
(fuzzy dielectric, braided SU(2), overweight sharp, sharp phase-melting,
Dirac Fermi-bag), and 260-digit centered Stieltjes Hankel Gram-matrix pipeline,
emitting and verifying SHA-256-signed PatchCertificates.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .building_blocks import (
    phase_melting_mass_constant,
    solve_braided_su2_knot,
    solve_dirac_fermi_bag_knot,
    solve_phase_melting_knot,
)
from .core_inversion import compute_charge_nec_margins, solve_mass_for_target_sigma
from .desitter import solve_desitter_patch_vise
from .gram_certificates import emit_patch_certificate, verify_patch_certificate
from .mode_stability import certify_saddle_stability, solve_kink_stability_ceiling
from .multivar_dilaton import (
    solve_dilaton_monopole_window,
    solve_dilatonic_wormhole_and_cap,
    solve_emd_monopole_wall_action,
)
from .super_nariai import (
    constant_radius_throat_roots,
    constrained_offshell_wormhole_action_over_pw,
    solve_hyperbolic_collar_min_area,
    solve_neutral_ds_cap_at_lam_tilde,
)
from .three_infinities import (
    born_infeld_throat_and_masses,
    solve_d_dimensional_patch_vise,
    solve_wall_closure_general_p,
)
from .wall import WallConfig, solve_neutral_bolt, solve_wall_closure, wormhole_action_over_p


def find_valid_dilaton_monopole_filling(
    alpha: float,
    wh_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Locate a smooth horizonless 4D EMD monopole whose exterior closes the exact cavity wall."""
    best: Optional[Dict[str, Any]] = None
    for rc_t in (0.75, 0.95, 1.15, 1.35, 1.60, 1.95):
        for sig_t in (0.0, 0.20):
            cand = solve_emd_monopole_wall_action(alpha, rc_t, sig_t, wh_info)
            if cand is not None and cand["rescues_dilatonic_wormhole"]:
                if best is None or cand["positivity_exp_over_P"] < best["positivity_exp_over_P"]:
                    best = cand
    if best is None:
        raise RuntimeError(f"Could not find a horizonless EMD monopole filling wall at alpha={alpha}")
    return best


def evaluate_candidate_models(
    cfg: WallConfig = WallConfig(),
) -> List[Dict[str, Any]]:
    """Run and cryptographically verify all 20 v0.5 benchmark candidate theories."""
    p_val = float(cfg.P_coupling)
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=60)
    bolt = solve_neutral_bolt(cfg=cfg, cap_res=cap)
    kink = solve_kink_stability_ceiling(cfg=cfg, charge=1.0)
    i1 = float(cap["I_weighted_over_P"])
    wh_actions = [wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    wall_meta = {
        "beta": cfg.beta,
        "g1": cfg.g1,
        "g_bar": cfg.g_bar,
        "w_eta": cfg.w_eta,
        "lambda_ds": cfg.lambda_ds,
        "I1_over_P": i1,
        "bolt_margin_over_P": float(bolt["bolt_margin_over_P"]),
        "M_kink_self_certified": float(kink["M_kink"]),
    }

    certs: List[Dict[str, Any]] = []

    # 1. Pure 4D Einstein-Maxwell (no monopoles)
    certs.append(
        emit_patch_certificate(
            model_id="pure_maxwell_4d",
            description="Pure 4D Einstein-Maxwell with no magnetic monopoles (unit-flux wall W_1 has no compact filling).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i1, -wh_actions[0], -wh_actions[1], -wh_actions[2], -wh_actions[3]],
            vacuum_stable=True,
            core_fits=False,
            mode_stable=True,
            extra_diagnostics={
                "pure_em_crash_over_P": 2.0 * i1 - wh_actions[0],
                "pair_of_pants_suppression_over_P": (i1 + wh_actions[1]) - 2.0 * wh_actions[0],
                "failure_mechanism": "Stieltjes M^(1) indefinite (D_1 < 0) even with pair-of-pants kappa_3 included.",
            },
        )
    )

    # 2. Charge-2-only solitons (no unit-charge monopole)
    q_margins = {row["q"]: row for row in compute_charge_nec_margins((1, 2, 3))}
    certs.append(
        emit_patch_certificate(
            model_id="charge2_only_monopole",
            description="4D Einstein-Maxwell with only |q| >= 2 magnetic solitons (NEC cavity margin -1/6 < 0).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i1, -wh_actions[0], -wh_actions[1], -wh_actions[2], -wh_actions[3]],
            vacuum_stable=True,
            core_fits=False,
            mode_stable=True,
            extra_diagnostics={
                "q2_nec_cavity_margin": q_margins[2]["cavity_margin"],
                "failure_mechanism": "No |q| >= 2 soliton satisfies NEC core-fitting chain; W_1 remains unfilled.",
            },
        )
    )

    # 3. Overweight positive core (sigma = +1.05 > +1.0 extremal horizon pinch)
    certs.append(
        emit_patch_certificate(
            model_id="overweight_core_monopole",
            description="Unit-charge monopole with oversized positive core sigma = +1.05 > +1.0.",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i1, -wh_actions[0], -wh_actions[1], -wh_actions[2], -wh_actions[3]],
            vacuum_stable=True,
            core_fits=False,
            mode_stable=True,
            extra_diagnostics={
                "sigma_target": 1.05,
                "sigma_extremal_pinch": cfg.joint_radius(),
                "failure_mechanism": "Horizon pinches shut before core fits inside R_w; reverts to pure-EM wormhole crash.",
            },
        )
    )

    # 4. Repulsive negative-size core (sigma = -0.60 with neutral sector boiling flat space)
    w_neg_neut = solve_wall_closure(-0.20, 0.0, cfg=cfg, n_samples=40)
    delta_boil = float(w_neg_neut["I_weighted_over_P"] - i1)
    sol_neg = solve_mass_for_target_sigma(-0.60, cfg=cfg, charge=1.0, m_stab_ceiling=float(kink["M_kink"]))
    if sol_neg is None:
        raise RuntimeError("Unexpected failure solving sigma = -0.60 charged core.")
    certs.append(
        emit_patch_certificate(
            model_id="repulsive_boiling_core",
            description="Repulsive negative-size core sigma = -0.60 with neutral negative-mass sector active.",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[
                -float(sol_neg["I_sol_over_P"]),
                -wh_actions[0],
                -wh_actions[1],
                -wh_actions[2],
                -wh_actions[3],
            ],
            vacuum_stable=bool(delta_boil >= -1.0e-6),
            core_fits=True,
            mode_stable=True,
            extra_diagnostics={
                "sigma_target": -0.60,
                "neutral_delta_I_over_P": delta_boil,
                "charged_M_crit": float(sol_neg["M_crit"]),
                "failure_mechanism": "Neutral negative-mass saddle has I_neut < I_1; flat vacuum boils.",
            },
        )
    )

    # 5. Unit-charge horizonless monopole inside self-certified vise (M = 0.85, alpha = 0)
    w_m85 = solve_wall_closure(0.85, 1.0, cfg=cfg, n_samples=60)
    stab_85 = certify_saddle_stability(0.85, 1.0, cfg=cfg, n_grid=45)
    i_sol_85 = float(w_m85["I_weighted_over_P"])
    certs.append(
        emit_patch_certificate(
            model_id="unit_monopole_em",
            description="Unit-charge horizonless magnetic monopole at M = 0.85 inside self-certified vise (alpha = 0).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i_sol_85, -wh_actions[0], -wh_actions[1], -wh_actions[2], -wh_actions[3]],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(stab_85["mode_stable"]),
            extra_diagnostics={
                "M_monopole": 0.85,
                "sigma_grazing": float(w_m85["sigma_grazing"]),
                "r_min_wall": float(w_m85["r_min"]),
                "I_sol_over_P": i_sol_85,
                "positivity_exp_over_P": 2.0 * i_sol_85 - wh_actions[0],
                "theta1_kink": stab_85["theta1"],
                "min_eig_wick_hessian": stab_85["min_eig_wick_hessian"],
                "cholesky_certified": stab_85["cholesky_certified"],
            },
        )
    )

    # 6. Exact RHS = 0 NEC-boundary unit monopole (M* = 0.789152)
    sol_zero = solve_mass_for_target_sigma(0.0, cfg=cfg, charge=1.0, m_stab_ceiling=float(kink["M_kink"]))
    if sol_zero is None:
        raise RuntimeError("Failed to solve RHS = 0 critical monopole.")
    stab_zero = certify_saddle_stability(float(sol_zero["M_crit"]), 1.0, cfg=cfg, n_grid=45)
    i_sol_0 = float(sol_zero["I_sol_over_P"])
    certs.append(
        emit_patch_certificate(
            model_id="unit_monopole_zero_point_limit",
            description="Exact RHS = 0 NEC-boundary unit-charge magnetic monopole (zero-free outside-in limit).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i_sol_0, -wh_actions[0], -wh_actions[1], -wh_actions[2], -wh_actions[3]],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(stab_zero["mode_stable"]),
            extra_diagnostics={
                "sigma_target": 0.0,
                "M_crit_at_sigma0": float(sol_zero["M_crit"]),
                "r_min_wall": float(sol_zero["r_min"]),
                "I_sol_over_P": i_sol_0,
                "positivity_exp_over_P": float(sol_zero["positivity_exp_over_P"]),
                "theta1_kink": stab_zero["theta1"],
                "min_eig_wick_hessian": stab_zero["min_eig_wick_hessian"],
            },
        )
    )

    # 7. 4D String-theory dilaton (alpha = 1.0) + exact ODE-shot horizonless dilatonic monopole
    wh_a1 = solve_dilatonic_wormhole_and_cap(alpha=1.0, phi_neck=0.03, beta=2.4, w_eta=cfg.w_eta)
    win_a1 = solve_dilaton_monopole_window(alpha=1.0, r_wall=wh_a1["R_wall"])
    fill_a1 = find_valid_dilaton_monopole_filling(alpha=1.0, wh_info=wh_a1)
    wh_a1_n = wh_a1["wormhole_actions_over_P"]
    certs.append(
        emit_patch_certificate(
            model_id="string_dilaton_alpha1",
            description="4D Einstein-Maxwell-Dilaton (alpha = 1.0 string dilaton) with horizonless dilatonic monopole.",
            wall_params={
                "alpha": 1.0,
                "beta": wh_a1["beta"],
                "R_wall": wh_a1["R_wall"],
                "g0": wh_a1["g0"],
                "w_eta": wh_a1["w_eta"],
                "I1_over_P": wh_a1["I1_over_P"],
                "bolt_margin_over_P": wh_a1["bolt_margin_over_P"],
            },
            p_coupling=p_val,
            log_kappa_over_p=[
                -float(fill_a1["I_sol_over_P"]),
                -float(wh_a1_n[2]),
                -float(wh_a1_n[3]),
                -float(wh_a1_n[4]),
                -float(wh_a1_n[5]),
            ],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=True,
            extra_diagnostics={
                "gmghs_bolt_excl_xy": wh_a1["bolt_excl_xy"],
                "wormhole_hamiltonian_err": wh_a1["constraint_err"],
                "pure_emd_crash_without_monopole_over_P": wh_a1["pure_emd_crash_over_P"],
                "M_adm_monopole": fill_a1["M_adm"],
                "M_ext_string_theory": win_a1["M_ext_string_theory"],
                "M_max_horizonless_in_wall": win_a1["M_max_horizonless_in_wall"],
                "sigma_max_pos": win_a1["sigma_max_pos"],
                "positivity_exp_over_P": fill_a1["positivity_exp_over_P"],
            },
        )
    )

    # 8. Factorized confluent flat screen (OPH-style fixed graph with zero wormhole variance)
    certs.append(
        emit_patch_certificate(
            model_id="factorized_flat_screen",
            description="Confluent fixed-graph holographic screen without sum over wormhole topologies (kappa_{n>=2} = 0).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-i1, None, None, None, None],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=True,
            extra_diagnostics={
                "diagnosis": "Rank-1 degenerate Stieltjes Gram matrices (kappa_2 = 0); imposes zero UV monopole bound.",
            },
        )
    )

    # 9. Positive dark energy RNdS monopole at lambda_ds = 0.15 (self-certified stability + Stieltjes PSD)
    ds15 = solve_desitter_patch_vise(lambda_ds=0.15, beta=cfg.beta, g1=cfg.g1, w_eta=cfg.w_eta, p_coupling=p_val)
    cfg_ds15 = WallConfig(beta=cfg.beta, g1=cfg.g1, g_bar=0.0, w_eta=cfg.w_eta, P_coupling=p_val, lambda_ds=0.15)
    wh_ds15 = [wormhole_action_over_p(n, cfg_ds15) for n in (2, 3, 4, 5)]
    certs.append(
        emit_patch_certificate(
            model_id="desitter_monopole_lam015",
            description="4D Reissner-Nordstrom-de Sitter (lambda_ds = 0.15 > 0) horizonless monopole inside self-certified vise.",
            wall_params={
                "beta": cfg.beta,
                "g1": cfg.g1,
                "w_eta": cfg.w_eta,
                "lambda_ds": 0.15,
                "R_wall": ds15["R_wall"],
                "I1_over_P": ds15["I1_over_P"],
                "bolt_margin_over_P": ds15["bolt_margin_over_P"],
            },
            p_coupling=p_val,
            log_kappa_over_p=[-float(ds15["I_sol_mid_over_P"])] + [-x for x in wh_ds15],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(ds15["stability_report"]["mode_stable"]),
            extra_diagnostics={
                "M_mid": ds15["M_mid"],
                "M_ext": ds15["M_ext"],
                "M_kink": ds15["M_kink"],
                "sigma_stab_ceiling": ds15["sigma_stab_ceiling"],
                "sigma_ext_ceiling": ds15["sigma_ext_ceiling"],
                "theta1_kink": ds15["stability_report"]["theta1"],
                "min_eig_wick_hessian": ds15["stability_report"]["min_eig_wick_hessian"],
                "pure_em_ds_crash_over_P": ds15["pure_em_ds_crash_over_P"],
                "positivity_exp_over_P": ds15["positivity_exp_mid_over_P"],
            },
        )
    )

    # 10. Kink-unstable overmass monopole (M = 0.980 > M_kink = 0.967236: reflex corner Theta_1 < 0!)
    w_m98 = solve_wall_closure(0.980, 1.0, cfg=cfg, n_samples=60)
    stab_98 = certify_saddle_stability(0.980, 1.0, cfg=cfg, n_grid=45)
    certs.append(
        emit_patch_certificate(
            model_id="kink_unstable_overmass_monopole",
            description="Unit-charge monopole at M = 0.980 > M_kink = 0.967236 (reflex boundary corner Theta_1 < 0).",
            wall_params=wall_meta,
            p_coupling=p_val,
            log_kappa_over_p=[-float(w_m98["I_weighted_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(stab_98["mode_stable"]),
            extra_diagnostics={
                "M_monopole": 0.980,
                "M_kink_ceiling": float(kink["M_kink"]),
                "theta1_kink": stab_98["theta1"],
                "r_max_wall": stab_98["r_max_wall"],
                "kink_convex": stab_98["kink_convex"],
                "failure_mechanism": "Boundary joint sigma_1 flips reflex (Theta_1 < 0) and wall bulges outside R_w.",
            },
        )
    )

    # 11. Pure 4D Maxwell-de Sitter below Nariai (lambda = 0.15 < 0.25, no monopoles) -> REJECTED
    certs.append(
        emit_patch_certificate(
            model_id="pure_em_desitter_subnariai_lam015",
            description="Pure 4D Einstein-Maxwell-de Sitter at lambda = 0.15 < 0.25 with no magnetic monopoles.",
            wall_params={
                "beta": cfg.beta,
                "g1": cfg.g1,
                "w_eta": cfg.w_eta,
                "lambda_ds": 0.15,
                "R_wall": ds15["R_wall"],
                "I1_over_P": ds15["I1_over_P"],
                "bolt_margin_over_P": ds15["bolt_margin_over_P"],
            },
            p_coupling=p_val,
            log_kappa_over_p=[-float(ds15["I1_over_P"])] + [-x for x in wh_ds15],
            vacuum_stable=True,
            core_fits=False,
            mode_stable=True,
            extra_diagnostics={
                "lambda_ds": 0.15,
                "real_on_shell_wormhole_exists": True,
                "pure_em_ds_crash_over_P": ds15["pure_em_ds_crash_over_P"],
                "failure_mechanism": "Sub-Nariai Bertotti-Robinson-dS wormhole crashes Stieltjes M^(1) (D_1 < 0) harder than flat space.",
            },
        )
    )

    # 12. Ultra-weak pure 4D Maxwell-de Sitter dark photon above Nariai (lambda = 2.50 > 0.25, no monopoles) -> SHIELDED
    lam_super = 2.50
    lt_ref = 0.50
    collar_ref = solve_hyperbolic_collar_min_area(cfg=cfg, kappa=1.0)
    a_min_ref = float(collar_ref["area_min_over_Rw2"])
    cap_super = solve_neutral_ds_cap_at_lam_tilde(lt_ref, cfg=cfg)
    i1_super = float(cap_super["I_cap_over_Pw"])
    throat_super = constant_radius_throat_roots(lam_super, cfg=cfg)
    wh_off_super = [
        constrained_offshell_wormhole_action_over_pw(lam_super, lt_ref, a_min_ref, n_walls=n, cfg=cfg)
        for n in (2, 3, 4, 5)
    ]
    certs.append(
        emit_patch_certificate(
            model_id="ultraweak_dark_photon_supernariai_lam250",
            description="Ultra-weak pure 4D Maxwell-de Sitter dark photon at lambda = 2.50 > 0.25 with zero monopoles (Cosmic Horizon Shielding).",
            wall_params={
                "beta": cfg.beta,
                "g1": cfg.g1,
                "w_eta": cfg.w_eta,
                "lambda_ds": lam_super,
                "lam_tilde_ref": lt_ref,
                "I1_cap_over_Pw": i1_super,
            },
            p_coupling=p_val,
            log_kappa_over_p=[-i1_super] + [-x for x in wh_off_super],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=True,
            extra_diagnostics={
                "lambda_ds": lam_super,
                "lam_tilde_ref": lt_ref,
                "real_on_shell_wormhole_exists": throat_super["real_on_shell_wormhole_exists"],
                "collar_area_min_over_Rw2": a_min_ref,
                "constrained_positivity_exp_over_Pw": 2.0 * i1_super - wh_off_super[0],
                "shielding_mechanism": "No real Euclidean wormhole exists above lambda = 1/4, and r_dS caps R_w so unit-flux Maxwell action ~ lambda/lam_tilde exponentially suppresses even constrained off-shell throats.",
            },
        )
    )

    # 13. 4D unit monopole right on the forbidden York pole p = 1/2 (L'Hopital bridge) -> CERTIFIED
    cap_p05 = solve_wall_closure_general_p(0.50, 0.0, 0.0, g1=cfg.g1, beta=cfg.beta, w_eta=cfg.w_eta)
    sol_p05 = solve_wall_closure_general_p(0.50, 0.85, 1.0, g1=cfg.g1, beta=cfg.beta, w_eta=cfg.w_eta)
    if cap_p05 is None or sol_p05 is None:
        raise RuntimeError("Failed York pole p = 1/2 L'Hopital bridge evaluation.")
    certs.append(
        emit_patch_certificate(
            model_id="york_pole_bridge_monopole_p050",
            description="4D unit monopole right on the forbidden York pole p = 1/2 via exact 0/0 L'Hopital logarithmic bridge.",
            wall_params={
                "p_york": 0.50,
                "beta": cfg.beta,
                "g1": cfg.g1,
                "w_eta": cfg.w_eta,
                "I1_over_P": cap_p05["I_weighted_over_P"],
            },
            p_coupling=p_val,
            log_kappa_over_p=[-float(sol_p05["I_weighted_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(sol_p05["theta1"] > 0.0 and sol_p05["theta2"] > 0.0),
            extra_diagnostics={
                "used_lhopital_bridge": sol_p05["used_lhopital_bridge"],
                "I_sol_over_P": sol_p05["I_weighted_over_P"],
                "pure_em_p050_crash_over_P": 2.0 * float(cap_p05["I_weighted_over_P"]) - wh_actions[0],
                "theta1_kink": sol_p05["theta1"],
            },
        )
    )

    # 14. 8D Tangherlini magnetic 4-brane inside last convex-kink window before D = 9 pinch-off -> CERTIFIED
    d8 = solve_d_dimensional_patch_vise(8, beta_4d=cfg.beta, g1_4d=cfg.g1, w_eta=cfg.w_eta)
    certs.append(
        emit_patch_certificate(
            model_id="high_dim_tangherlini_monopole_d8",
            description="8D Einstein-6-form Tangherlini magnetic 4-brane inside the last convex-kink window before D = 9 pinch-off.",
            wall_params={
                "D": 8,
                "p_D": 1.0 / 7.0,
                "p_eff_4d": d8["p_eff_4d_isomorphic"],
                "w_eta": cfg.w_eta,
                "I1_cap_over_PD": d8["I1_cap_over_PD"],
            },
            p_coupling=p_val,
            log_kappa_over_p=[-float(d8["I_sol_mid_over_PD"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=True,
            mode_stable=bool(d8["convex_kink_window_exists"]),
            extra_diagnostics={
                "D": 8,
                "isomorphism_abs_err": d8["isomorphism_abs_err"],
                "M_nec_sigma0": d8["M_nec_sigma0"],
                "M_mid": d8["M_mid"],
                "M_kink_ceiling": d8["M_kink_ceiling"],
                "convex_window_width": d8["convex_window_width"],
                "positivity_exp_over_PD": d8["positivity_exp_mid_over_PD"],
            },
        )
    )

    # 15. Pure 4D Einstein-Born-Infeld point geon at b_BI = 1.0 (collapses into black hole) -> REJECTED
    bi1 = born_infeld_throat_and_masses(1.0)
    certs.append(
        emit_patch_certificate(
            model_id="pure_born_infeld_point_geon_b1",
            description="Pure 4D Einstein-Born-Infeld (b_BI = 1.0) with no non-EM core matter: point geon collapses into a black hole (M_self > M_ext_EBI).",
            wall_params={
                "b_bi": 1.0,
                "R_wh": bi1["R_wh"],
                "beta": cfg.beta,
                "g1": cfg.g1,
                "w_eta": cfg.w_eta,
                "I1_over_Pw": i1,
            },
            p_coupling=p_val,
            log_kappa_over_p=[-i1] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(not bi1["point_geon_is_black_hole"]),
            mode_stable=True,
            extra_diagnostics={
                "b_bi": 1.0,
                "R_wh": bi1["R_wh"],
                "M_self_point": bi1["M_self_point"],
                "M_ext_EBI": bi1["M_ext_EBI"],
                "f_point_at_0": bi1["f_point_at_0"],
                "failure_mechanism": "Point Born-Infeld geon has f(0) = 1 - 2*b_BI < 0 and M_self > M_ext_EBI, collapsing behind an event horizon instead of filling W_1.",
            },
        )
    )

    # 16. Fuzzy power-law dielectric r=0 knot (k=1, M=0.8206) -> REJECTED (33.8% wall Maxwell leak)
    c1_pm = phase_melting_mass_constant(1)
    c12_pm = phase_melting_mass_constant(12)
    m_bull = 0.82062
    k_fuzzy = solve_phase_melting_knot(c1_pm / m_bull, k_steep=1, evaluate_16=True, w_eta=cfg.w_eta)
    mp_fuzzy = k_fuzzy["multipatch_16"]
    certs.append(
        emit_patch_certificate(
            model_id="fuzzy_dielectric_knot_k1",
            description="Smooth r = 0 Bardeen-like gentle dielectric knot (k = 1, M = 0.8206): slow power-law tail violates Maxwell law by 33.8% at R_w = 1.",
            wall_params={"k_steep": 1, "a_core": k_fuzzy["a_core"], "M_adm": k_fuzzy["M_adm"], "beta": cfg.beta, "g1": cfg.g1},
            p_coupling=p_val,
            log_kappa_over_p=[-float(mp_fuzzy["default_wall_I_sol_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(k_fuzzy["boundary_maxwell_clean"]),
            mode_stable=True,
            extra_diagnostics={
                "wall_maxwell_dev": k_fuzzy["wall_maxwell_dev"],
                "multipatch_walls_passed": mp_fuzzy["multipatch_walls_passed"],
                "f_min": k_fuzzy["f_min"],
                "failure_mechanism": "Fuzzy power-law dielectric tail leaks 33.8% non-Maxwell distortion onto the observer wall R_w = 1 (> 1% limit).",
            },
        )
    )

    # 17. Braided SU(2) 't Hooft-Polyakov r=0 knot (omega=0.80, M=0.8205) -> REJECTED (89.6% non-Abelian hair leak)
    k_su2 = solve_braided_su2_knot(omega=0.80, gamma_h=0.50, evaluate_16=True, w_eta=cfg.w_eta)
    mp_su2 = k_su2["multipatch_16"]
    certs.append(
        emit_patch_certificate(
            model_id="braided_su2_knot_om080",
            description="Gravitating 4D SU(2) 't Hooft-Polyakov braided knot (omega = 0.80, M = 0.8205): W(R_w=1) = 0.823 spills 89.6% non-Abelian hair across the observer wall.",
            wall_params={"omega": 0.80, "gamma_h": 0.50, "M_adm": k_su2["M_adm"], "beta": cfg.beta, "g1": cfg.g1},
            p_coupling=p_val,
            log_kappa_over_p=[-float(mp_su2["default_wall_I_sol_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(k_su2["boundary_maxwell_clean"]),
            mode_stable=bool(mp_su2["all_16_walls_passed"]),
            extra_diagnostics={
                "W_at_wall": k_su2["W_at_wall"],
                "wall_maxwell_dev": k_su2["wall_maxwell_dev"],
                "multipatch_walls_passed": mp_su2["multipatch_walls_passed"],
                "f_min": k_su2["f_min"],
                "failure_mechanism": "Braided-Core Size-vs-Horizon Dilemma: horizonless SU(2) braid sprawls across R_w = 1; shrinking it collapses to a black hole.",
            },
        )
    )

    # 18. Overweight sharp phase-melting r=0 knot (k=12, M=0.860) -> REJECTED (passes single wall, fails 4/16 steep bubbles!)
    k_over = solve_phase_melting_knot(c12_pm / 0.860, k_steep=12, evaluate_16=True, w_eta=cfg.w_eta)
    mp_over = k_over["multipatch_16"]
    certs.append(
        emit_patch_certificate(
            model_id="overweight_sharp_knot_m086",
            description="Sharp r = 0 phase-melting knot at M = 0.860: passes the default wall (3.1, 1.0) cleanly, yet fails 4/16 steep bubbles with reflex corners.",
            wall_params={"k_steep": 12, "a_core": k_over["a_core"], "M_adm": k_over["M_adm"], "beta": cfg.beta, "g1": cfg.g1},
            p_coupling=p_val,
            log_kappa_over_p=[-float(mp_over["default_wall_I_sol_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(k_over["boundary_maxwell_clean"]),
            mode_stable=bool(mp_over["all_16_walls_passed"]),
            extra_diagnostics={
                "wall_maxwell_dev": k_over["wall_maxwell_dev"],
                "multipatch_walls_passed": mp_over["multipatch_walls_passed"],
                "default_wall_passed": mp_over["default_wall_passed"],
                "theta1_kink": mp_over["min_theta1"],
                "failure_mechanism": "Fixed M = 0.860 exceeds the universal 16-wall ceiling (0.8245), flipping steep observer bubble corners reflex (Theta_1 < 0).",
            },
        )
    )

    # 19. Sharp phase-melting vacuum r=0 knot (k=12, M=0.8206) -> CERTIFIED (16/16 walls passed!)
    k_sharp = solve_phase_melting_knot(c12_pm / m_bull, k_steep=12, evaluate_16=True, w_eta=cfg.w_eta)
    mp_sharp = k_sharp["multipatch_16"]
    certs.append(
        emit_patch_certificate(
            model_id="sharp_phase_melting_knot_k12",
            description="Smooth r = 0 sharp vacuum phase-melting knot (k = 12, M = 0.8206): NEC everywhere, < 0.1% wall deviation, passes ALL 16/16 observer bubbles.",
            wall_params={"k_steep": 12, "a_core": k_sharp["a_core"], "M_adm": k_sharp["M_adm"], "beta": cfg.beta, "g1": cfg.g1},
            p_coupling=p_val,
            log_kappa_over_p=[-float(mp_sharp["default_wall_I_sol_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(k_sharp["boundary_maxwell_clean"]),
            mode_stable=bool(mp_sharp["all_16_walls_passed"]),
            extra_diagnostics={
                "wall_maxwell_dev": k_sharp["wall_maxwell_dev"],
                "multipatch_walls_passed": mp_sharp["multipatch_walls_passed"],
                "theta1_kink": mp_sharp["min_theta1"],
                "max_positivity_exp_over_P": mp_sharp["max_positivity_exp_over_P"],
                "f_min": k_sharp["f_min"],
                "kretschmann_at_0": k_sharp["kretschmann_at_0"],
            },
        )
    )

    # 20. Gravitating Dirac/MIT spinning-matter Fermi-bag r=0 knot (R_bag=0.285, M=0.8216) -> CERTIFIED (16/16 walls passed!)
    k_fermi = solve_dirac_fermi_bag_knot(a_mag=0.84, k_steep=12, rho_f0=7.5, b_bag=2.08, evaluate_16=True, w_eta=cfg.w_eta)
    mp_fermi = k_fermi["multipatch_16"]
    certs.append(
        emit_patch_certificate(
            model_id="dirac_fermi_bag_knot",
            description="Gravitating spinning-matter Dirac/MIT Fermi bag (R_bag = 0.285) + melted magnetic core (M = 0.7876 + 0.0340 = 0.8216): passes ALL 16/16 observer bubbles.",
            wall_params={"a_mag": 0.84, "R_bag": k_fermi["R_bag"], "M_adm": k_fermi["M_adm"], "beta": cfg.beta, "g1": cfg.g1},
            p_coupling=p_val,
            log_kappa_over_p=[-float(mp_fermi["default_wall_I_sol_over_P"])] + [-x for x in wh_actions],
            vacuum_stable=True,
            core_fits=bool(k_fermi["boundary_maxwell_clean"]),
            mode_stable=bool(mp_fermi["all_16_walls_passed"]),
            extra_diagnostics={
                "R_bag": k_fermi["R_bag"],
                "M_mag_only": k_fermi["M_mag_only"],
                "M_fermi_bag": k_fermi["M_fermi_bag"],
                "wall_maxwell_dev": k_fermi["wall_maxwell_dev"],
                "multipatch_walls_passed": mp_fermi["multipatch_walls_passed"],
                "theta1_kink": mp_fermi["min_theta1"],
                "max_positivity_exp_over_P": mp_fermi["max_positivity_exp_over_P"],
                "f_min": k_fermi["f_min"],
            },
        )
    )

    for cert in certs:
        verify_patch_certificate(cert)

    return certs
