"""Comprehensive 94-test pytest suite for Certified Finite-Patch Holography (`certified_patch_bounds` v1.0.0)."""

from __future__ import annotations

import copy
from decimal import Decimal, localcontext
import hashlib
import json
import math
import pytest

from certified_patch_bounds import (
    E_EM_HL,
    E_STRONG_MZ_HL,
    LAMBDA_NARIAI_MAX,
    CertificateTamperError,
    WallConfig,
    audit_one_loop_prefactor_robustness,
    audit_reflex_corner_monopole_saddles,
    born_infeld_throat_and_masses,
    build_centered_stieltjes_matrices,
    build_underground_lab_target_card,
    certify_conformal_wall_hessian,
    certify_saddle_stability,
    cold_extremal_horizon,
    compare_winner1_vs_winner2_real_world,
    compute_charge_nec_margins,
    compute_local_knot_kinematics,
    compute_low_velocity_stopping_power,
    compute_tightened_sky_bullseye,
    compute_two_sided_core_vise,
    compute_universal_16wall_bullseye,
    compute_windchime_gravitational_impulse,
    constant_radius_throat_roots,
    constrained_offshell_wormhole_action_over_pw,
    cumulants_from_log_over_p,
    det3_decimal,
    emit_patch_certificate,
    evaluate_candidate_models,
    evaluate_winner1_dark_plasma_instability,
    evaluate_winner1_relic_production_channels,
    exact_ldlt_or_witness,
    find_valid_dilaton_monopole_filling,
    flat_throat_closure_deficit,
    force_to_gravity_ratio,
    map_4d_pinch_off_boundary,
    nariai_gauge_coupling_floor,
    optimize_patch_ensemble,
    phase_melting_mass_constant,
    run_black_hole_booby_trap_suite,
    run_natures_menu_audit,
    run_super_nariai_shielding_sweep,
    run_winner1_sky_sweep,
    scan_varying_radius_annular_wormholes,
    simulate_knot_mass_inflation,
    solve_born_infeld_monopole_wall,
    solve_braided_su2_knot,
    solve_campfire_ledge_hypothesis_test,
    solve_cosmological_horizon_bolt,
    solve_d_dimensional_patch_vise,
    solve_desitter_patch_vise,
    solve_dilaton_monopole_window,
    solve_dilatonic_wormhole_and_cap,
    solve_dirac_fermi_bag_knot,
    solve_dirichlet_bvp_general_p,
    solve_electron_outside_bag_check,
    solve_hyperbolic_collar_min_area,
    solve_kink_stability_ceiling,
    solve_mass_for_target_sigma,
    solve_neutral_bolt,
    solve_neutral_ds_cap_at_lam_tilde,
    solve_neutrino_pauli_and_ghost_check,
    solve_phase_melting_knot,
    solve_stellar_bh_millisecond_stopwatch,
    solve_three_forces_wall_classification,
    solve_three_generations_vise_and_gaps,
    solve_wall_closure,
    solve_wall_closure_general_p,
    solve_winner2_ordinary_matter_check,
    solve_winner2_qcd_nuclear_scale,
    sweep_born_infeld_field_ceiling,
    sweep_infinite_dimensions,
    sweep_overloaded_black_hole_bounce,
    sweep_york_stiffness_infinity,
    test_degenerate_inner_horizon_tuning as check_degenerate_inner_horizon_tuning,
    verify_finite_eps_convergence,
    verify_patch_certificate,
    verify_super_nariai_monotonicity,
    verify_thermodynamic_identity,
    verify_unconfined_fermi_repulsion,
    winner1_knot_sky_point,
    winner2_bag_sky_point,
    wormhole_action_over_p,
)


def _rehash(cert: dict) -> dict:
    """Recompute SHA-256 on a tampered payload to prove algebraic checks catch re-signed forgeries."""
    body = {k: v for k, v in cert.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    out = dict(body)
    out["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return out


# =============================================================================
# v0.1 Core Reproduction, Euler-Characteristic, Vise, Dilaton, & Tamper Tests
# =============================================================================

def test_paper_cap_reproduction():
    cfg = WallConfig()
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg)
    assert abs(cap["I_weighted_over_P"] - (-4.58799)) < 1.0e-4
    assert abs(cap["theta1"] - 1.78017) < 1.0e-4
    assert abs(cap["theta2"] - 2.82978) < 1.0e-4
    assert cap["r_end_err"] < 1.0e-9


def test_paper_neutral_bolt_reproduction():
    cfg = WallConfig()
    bolt = solve_neutral_bolt(cfg=cfg)
    assert abs(bolt["M_bolt"] - 0.08039) < 1.0e-4
    assert abs(bolt["I_bolt_over_P"] - (-4.45396)) < 1.0e-4
    assert abs(bolt["bolt_margin_over_P"] - 0.13404) < 2.0e-4


def test_pure_em_wormhole_crash_exponent():
    cfg = WallConfig()
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg)
    i1 = cap["I_weighted_over_P"]
    i2 = wormhole_action_over_p(2, cfg)
    assert abs(i2 - (-11.0)) < 1.0e-12
    assert abs((2.0 * i1 - i2) - 1.82402) < 2.0e-4


def test_thermodynamic_identity_monopole():
    cfg = WallConfig()
    for mv in (0.85, 0.92):
        res = verify_thermodynamic_identity(mass=mv, charge=1.0, cfg=cfg)
        assert res["abs_err"] < 1.0e-4


def test_gauss_bonnet_n_wall_affine_and_pair_of_pants():
    for g_bar in (0.0, 0.25):
        cfg = WallConfig(g_bar=g_bar)
        i2 = wormhole_action_over_p(2, cfg)
        i3 = wormhole_action_over_p(3, cfg)
        i4 = wormhole_action_over_p(4, cfg)
        assert abs((i2 + i4) - 2.0 * i3) < 1.0e-12
        if g_bar == 0.0:
            assert abs(i3 - (2.0 * math.pi - 16.5)) < 1.0e-12
            cap = solve_wall_closure(0.0, 0.0, cfg=cfg)
            pants_supp = (cap["I_weighted_over_P"] + i3) - 2.0 * i2
            assert pants_supp > 7.0


def test_euler_characteristic_det_c0_equals_2k2_cubed():
    for g_bar in (0.0, 0.25):
        cfg = WallConfig(g_bar=g_bar, P_coupling=30.0)
        cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=40)
        log_k = [-cap["I_weighted_over_P"]] + [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
        cumulants = cumulants_from_log_over_p(log_k, cfg.P_coupling)
        c0_mat, _, _ = build_centered_stieltjes_matrices(cumulants)
        with localcontext() as ctx:
            ctx.prec = 260
            det_c0 = det3_decimal(c0_mat)
            target = Decimal(2) * (cumulants[1] ** 3)
            rel_err = abs(det_c0 - target) / target
            assert rel_err < Decimal("1e-130")


def test_rhs_zero_point_solve_no_r0_eval():
    cfg = WallConfig()
    sol0 = solve_mass_for_target_sigma(0.0, cfg=cfg, charge=1.0)
    assert sol0 is not None
    assert abs(sol0["M_crit"] - 0.789151) < 5.0e-4
    assert sol0["rescues_positivity"] is True
    assert sol0["positivity_exp_over_P"] < -5.0


def test_finite_eps_limit_convergence():
    cfg = WallConfig()
    conv = verify_finite_eps_convergence(cfg=cfg, gamma_nec=0.25)
    assert conv["max_rhs_residual"] < 1.0e-11
    assert conv["cauchy_tail_diff"] < 1.0e-5
    assert conv["all_horizonless"] is True


def test_two_sided_core_vise_thresholds():
    cfg = WallConfig()
    vise = compute_two_sided_core_vise(cfg=cfg, n_sweep=7)
    th = vise["thresholds"]
    assert abs(th["M_min_at_sigma0"] - 0.789151) < 5.0e-4
    assert abs(th["M_stab_ceiling"] - 0.96723578) < 1.0e-5
    assert abs(th["sigma_stab_ceiling"] - 0.84395) < 1.5e-3
    assert th["sigma_extremal_ceiling"] == 1.0
    assert th["sigma_zero_adm_mass"] < -3.0


def test_neutral_negative_core_boils_vacuum():
    cfg = WallConfig()
    i1 = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=35)["I_weighted_over_P"]
    for m_n in (-0.8, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4):
        delta = solve_wall_closure(m_n, 0.0, cfg=cfg, n_samples=35)["I_weighted_over_P"] - i1
        if m_n < -1.0e-9:
            assert delta < -1.0e-6
        else:
            assert delta >= -1.0e-9


def test_charge_ge2_nec_exclusion():
    margins = {r["q"]: r for r in compute_charge_nec_margins((1, 2, 3))}
    assert margins[1]["admissible_under_nec"] is True
    assert abs(margins[1]["cavity_margin"] - (1.0 / 3.0)) < 1.0e-12
    assert margins[2]["admissible_under_nec"] is False
    assert abs(margins[2]["cavity_margin"] - (-1.0 / 6.0)) < 1.0e-12
    assert margins[3]["admissible_under_nec"] is False


def test_stieltjes_pure_em_negative_norm_witness_matches_eq46():
    cfg = WallConfig(P_coupling=25.0)
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=40)
    log_k = [-cap["I_weighted_over_P"]] + [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    cumulants = cumulants_from_log_over_p(log_k, cfg.P_coupling)
    _, m1_mat, _ = build_centered_stieltjes_matrices(cumulants)
    res = exact_ldlt_or_witness(m1_mat, cumulants[0])
    assert res["classification"] == "INDEFINITE_CRASH"
    assert res["first_negative_pivot_index"] == 1
    assert res["witness_quad_form"] < 0
    with localcontext() as ctx:
        ctx.prec = 260
        k1, k2 = cumulants[0], cumulants[1]
        expected_c = (k2 + k1 * k1) / k1
        u_poly = res["witness_uncentered_bubble_poly"]
        assert abs(u_poly[1] - Decimal(1)) < Decimal("1e-200")
        assert abs(u_poly[2]) < Decimal("1e-200")
        rel_c = abs((-u_poly[0]) - expected_c) / expected_c
        assert rel_c < Decimal("1e-200")


def test_stieltjes_monopole_all_six_pivots_positive():
    cfg = WallConfig(P_coupling=25.0)
    w_m85 = solve_wall_closure(0.85, 1.0, cfg=cfg, n_samples=40)
    log_k = [-w_m85["I_weighted_over_P"]] + [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    cumulants = cumulants_from_log_over_p(log_k, cfg.P_coupling)
    c0_mat, m1_mat, _ = build_centered_stieltjes_matrices(cumulants)
    r0 = exact_ldlt_or_witness(c0_mat, cumulants[0])
    r1 = exact_ldlt_or_witness(m1_mat, cumulants[0])
    assert r0["classification"] == "STRICT_PSD_CERTIFIED"
    assert r1["classification"] == "STRICT_PSD_CERTIFIED"
    assert all(d > 0 for d in r0["D"])
    assert all(d > 0 for d in r1["D"])
    assert r0["sos_max_rel_err"] < Decimal("1e-200")
    assert r1["sos_max_rel_err"] < Decimal("1e-200")


def test_factorized_flat_screen_rank1_degenerate():
    cfg = WallConfig(P_coupling=25.0)
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=40)
    cert = emit_patch_certificate(
        model_id="test_flat",
        description="Rank-1 factorized screen.",
        wall_params={"beta": cfg.beta},
        p_coupling=cfg.P_coupling,
        log_kappa_over_p=[-cap["I_weighted_over_P"], None, None, None, None],
        vacuum_stable=True,
        core_fits=True,
    )
    assert cert["status"] == "DIAGNOSED_FACTORIZED_FLAT_SCREEN"
    assert cert["C0_ldlt"]["D_signs"] == [1, 0, 0]
    assert cert["M1_ldlt"]["D_signs"] == [1, 0, 0]
    assert verify_patch_certificate(cert) is True


def test_multipatch_intersection_strictly_tightens_default_wall():
    ens = optimize_patch_ensemble(
        betas=(2.2, 3.1),
        g1s=(1.0, 2.2),
        w_eta=5.5,
        mass_grid=(0.82, 0.88, 0.94),
    )
    assert ens["strongest_crash_wall"]["pure_em_crash_over_P"] > 3.0
    gains = [row["tightening_gain"] for row in ens["multipatch_intersection_curve"]]
    assert all(g > 0.02 for g in gains)


def test_dilaton_gmghs_bolt_exclusion_and_wormhole_constraint():
    for alpha in (0.0, 1.0, math.sqrt(3.0)):
        wh = solve_dilatonic_wormhole_and_cap(alpha=alpha, phi_neck=0.03, beta=2.4)
        assert wh["bolt_excl_xy"] > 1.0 - 1.0e-12 if alpha == 0.0 else wh["bolt_excl_xy"] > 1.0
        assert wh["constraint_err"] < 1.0e-11
        assert wh["pure_emd_crash_over_P"] > 2.0
        assert wh["bolt_margin_over_P"] > 0.05


def test_dilaton_monopole_mass_ceiling_and_wall_rescue():
    wh0 = solve_dilatonic_wormhole_and_cap(alpha=0.0, phi_neck=0.03, beta=2.4)
    wh1 = solve_dilatonic_wormhole_and_cap(alpha=1.0, phi_neck=0.03, beta=2.4)
    wh3 = solve_dilatonic_wormhole_and_cap(alpha=math.sqrt(3.0), phi_neck=0.03, beta=2.4)
    w0 = solve_dilaton_monopole_window(0.0, wh0["R_wall"])
    w1 = solve_dilaton_monopole_window(1.0, wh1["R_wall"])
    w3 = solve_dilaton_monopole_window(math.sqrt(3.0), wh3["R_wall"])
    assert w0["M_max_horizonless_in_wall"] > w1["M_max_horizonless_in_wall"] > w3["M_max_horizonless_in_wall"]
    assert w3["sigma_max_pos"] > w0["sigma_max_pos"]
    fill1 = find_valid_dilaton_monopole_filling(1.0, wh1)
    assert fill1["rescues_dilatonic_wormhole"] is True
    assert fill1["positivity_exp_over_P"] < 0.0


def test_all_20_candidate_models_certified_and_verified():
    certs = evaluate_candidate_models(WallConfig())
    assert len(certs) == 20
    by_id = {c["model_id"]: c for c in certs}
    assert by_id["pure_maxwell_4d"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["charge2_only_monopole"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["overweight_core_monopole"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["repulsive_boiling_core"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["unit_monopole_em"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["unit_monopole_zero_point_limit"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["string_dilaton_alpha1"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["factorized_flat_screen"]["status"] == "DIAGNOSED_FACTORIZED_FLAT_SCREEN"
    assert by_id["desitter_monopole_lam015"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["kink_unstable_overmass_monopole"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["kink_unstable_overmass_monopole"]["gates"]["mode_stable"] is False
    assert by_id["pure_em_desitter_subnariai_lam015"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["pure_em_desitter_subnariai_lam015"]["M1_ldlt"]["D_signs"] == [1, -1, 1]
    assert by_id["ultraweak_dark_photon_supernariai_lam250"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["ultraweak_dark_photon_supernariai_lam250"]["M1_ldlt"]["D_signs"] == [1, 1, 1]
    assert by_id["york_pole_bridge_monopole_p050"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["york_pole_bridge_monopole_p050"]["extra_diagnostics"]["used_lhopital_bridge"] is True
    assert by_id["high_dim_tangherlini_monopole_d8"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["high_dim_tangherlini_monopole_d8"]["M1_ldlt"]["D_signs"] == [1, 1, 1]
    assert by_id["pure_born_infeld_point_geon_b1"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["pure_born_infeld_point_geon_b1"]["M1_ldlt"]["D_signs"] == [1, -1, 1]
    assert by_id["fuzzy_dielectric_knot_k1"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["fuzzy_dielectric_knot_k1"]["gates"]["core_fits"] is False
    assert by_id["braided_su2_knot_om080"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["braided_su2_knot_om080"]["gates"]["core_fits"] is False
    assert by_id["overweight_sharp_knot_m086"]["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert by_id["overweight_sharp_knot_m086"]["gates"]["mode_stable"] is False
    assert by_id["sharp_phase_melting_knot_k12"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["sharp_phase_melting_knot_k12"]["extra_diagnostics"]["multipatch_walls_passed"] == 16
    assert by_id["dirac_fermi_bag_knot"]["status"] == "CERTIFIED_GRAVITATIONAL"
    assert by_id["dirac_fermi_bag_knot"]["extra_diagnostics"]["multipatch_walls_passed"] == 16
    for c in certs:
        assert verify_patch_certificate(c) is True


def _sample_certs():
    cfg = WallConfig(P_coupling=20.0)
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg, n_samples=35)
    w85 = solve_wall_closure(0.85, 1.0, cfg=cfg, n_samples=35)
    whs = [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    c_pass = emit_patch_certificate(
        "m_pass", "pass", {"beta": cfg.beta}, cfg.P_coupling, [-w85["I_weighted_over_P"]] + whs, True, True
    )
    c_fail = emit_patch_certificate(
        "m_fail", "fail", {"beta": cfg.beta}, cfg.P_coupling, [-cap["I_weighted_over_P"]] + whs, True, False
    )
    return c_pass, c_fail


def test_tamper_hash_mismatch_raises():
    c_pass, _ = _sample_certs()
    bad = copy.deepcopy(c_pass)
    bad["wall_params"]["beta"] = 9.9
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(bad)


def test_tamper_forged_ldlt_pivot_rehashed_raises():
    c_pass, _ = _sample_certs()
    bad = copy.deepcopy(c_pass)
    bad["M1_ldlt"]["D_str"][1] = "1.23456789e+10"
    bad = _rehash(bad)
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(bad)


def test_tamper_forged_status_upgrade_rehashed_raises():
    _, c_fail = _sample_certs()
    bad = copy.deepcopy(c_fail)
    bad["status"] = "CERTIFIED_GRAVITATIONAL"
    bad = _rehash(bad)
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(bad)


def test_tamper_forged_witness_rehashed_raises():
    _, c_fail = _sample_certs()
    bad = copy.deepcopy(c_fail)
    bad["M1_ldlt"]["witness_centered_str"] = ["1", "0", "0"]
    bad = _rehash(bad)
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(bad)


def test_tamper_altered_cumulant_rehashed_raises():
    c_pass, _ = _sample_certs()
    bad = copy.deepcopy(c_pass)
    bad["cumulants_str"][0] = "9.99999999e+20"
    bad = _rehash(bad)
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(bad)


# =============================================================================
# v0.2 Option 3 (Self-Certified Mode Stability) & Option 1 (Dark Energy Lambda > 0)
# =============================================================================

def test_self_certified_kink_ceiling_derives_09672_from_scratch():
    res = solve_kink_stability_ceiling(WallConfig(), charge=1.0)
    assert abs(res["M_kink"] - 0.96723578) < 1.0e-6
    assert abs(res["theta1_at_kink"]) < 1.0e-8
    assert res["theta2_at_kink"] > 0.9


def test_conformal_wall_hessian_cholesky_positive_definite():
    cfg = WallConfig()
    for m, q in ((0.0, 0.0), (0.85, 1.0)):
        h_res = certify_conformal_wall_hessian(m, q, cfg=cfg, n_grid=51)
        assert h_res["cholesky_certified"] is True
        assert h_res["wick_hessian_pd"] is True
        assert h_res["min_eig_wick_hessian"] > 0.5
        assert h_res["on_shell_action_diff"] < 5.0e-3


def test_saddle_stability_accepts_m085_and_rejects_reflex_m098():
    cfg = WallConfig()
    s85 = certify_saddle_stability(0.85, 1.0, cfg=cfg, n_grid=45)
    assert s85["mode_stable"] is True
    assert s85["kink_convex"] is True
    assert s85["canonical_convex"] is True

    s98 = certify_saddle_stability(0.980, 1.0, cfg=cfg, n_grid=45)
    assert s98["mode_stable"] is False
    assert s98["kink_convex"] is False
    assert s98["theta1"] < -0.05


def test_multipatch_self_certified_kink_pinches_window_20x():
    cfg_def = WallConfig(beta=3.1, g1=1.0)
    cfg_steep = WallConfig(beta=3.5, g1=2.2)
    w_def = solve_kink_stability_ceiling(cfg_def)["M_kink"] - solve_mass_for_target_sigma(0.0, cfg_def)["M_crit"]
    w_st = solve_kink_stability_ceiling(cfg_steep)["M_kink"] - solve_mass_for_target_sigma(0.0, cfg_steep)["M_crit"]
    assert 0.0 < w_st < 0.01
    assert w_def / w_st > 20.0


def test_desitter_cold_extremal_sigma_equals_rwall_identity():
    for lam in (0.0, 0.05, 0.12, 0.20, 0.249, LAMBDA_NARIAI_MAX):
        hor = cold_extremal_horizon(lam, charge=1.0)
        assert hor["identity_abs_err"] < 1.0e-14
        assert hor["R_wall"] >= 1.0
        assert hor["K_sigma"] <= 1.0e-12


def test_desitter_extremal_limit_approaches_half_wormhole_action():
    cfg = WallConfig(lambda_ds=0.15)
    m_ext = cfg.cold_extremal_mass(1.0)
    w_95 = solve_wall_closure(0.95 * m_ext, 1.0, cfg=cfg, n_samples=50)
    w_998 = solve_wall_closure(0.998 * m_ext, 1.0, cfg=cfg, n_samples=50)
    assert w_95["I_fixed_flux_over_P"] < w_998["I_fixed_flux_over_P"] < 0.0
    assert abs(w_998["I_fixed_flux_over_P"]) < 0.40


def test_desitter_thermodynamic_identity():
    cfg = WallConfig(lambda_ds=0.15)
    m_ext = cfg.cold_extremal_mass(1.0)
    res = verify_thermodynamic_identity(mass=0.85 * m_ext, charge=1.0, cfg=cfg)
    assert res["abs_err"] < 1.0e-4


def test_desitter_sweep_monotonicity_and_certificates():
    rows = [solve_desitter_patch_vise(lam) for lam in (0.0, 0.10, 0.20, 0.24)]
    for i in range(len(rows) - 1):
        assert rows[i + 1]["pure_em_ds_crash_over_P"] > rows[i]["pure_em_ds_crash_over_P"]
        assert rows[i + 1]["bolt_margin_over_P"] > rows[i]["bolt_margin_over_P"]
        assert rows[i + 1]["M_ext"] < rows[i]["M_ext"]
        assert rows[i + 1]["M_kink"] < rows[i]["M_kink"]
        assert rows[i + 1]["sigma_stab_ceiling"] > rows[i]["sigma_stab_ceiling"]
    for row in rows:
        assert row["certificate_status"] == "CERTIFIED_GRAVITATIONAL"
        assert row["thermo_abs_err"] < 1.0e-4
        assert row["sigma_ext_identity_err"] < 1.0e-14


def test_ultracold_nariai_breakdown_above_quarter():
    with pytest.raises(ValueError, match="Nariai"):
        WallConfig(lambda_ds=0.26).joint_radius()
    with pytest.raises(ValueError, match="Nariai"):
        cold_extremal_horizon(0.26, charge=1.0)
    fl = nariai_gauge_coupling_floor(1.0e-120)
    assert fl["alpha_identity_err"] < 1.0e-134
    assert fl["e_min_nariai"] > 0.0


def test_tamper_forged_mode_stable_rehashed_raises():
    cfg = WallConfig(P_coupling=20.0)
    w98 = solve_wall_closure(0.980, 1.0, cfg=cfg, n_samples=40)
    whs = [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    c_kink = emit_patch_certificate(
        "kink_fail",
        "reflex kink",
        {"beta": cfg.beta},
        cfg.P_coupling,
        [-w98["I_weighted_over_P"]] + whs,
        vacuum_stable=True,
        core_fits=True,
        mode_stable=False,
        extra_diagnostics={"theta1_kink": w98["theta1"]},
    )
    assert verify_patch_certificate(c_kink) is True
    forged = copy.deepcopy(c_kink)
    forged["gates"]["mode_stable"] = True
    forged["status"] = "CERTIFIED_GRAVITATIONAL"
    forged = _rehash(forged)
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(forged)


# =============================================================================
# v0.3 Super-Nariai Wormhole No-Go, Magnetic Cosmological Bolts & Shielding
# =============================================================================

def test_constant_radius_throat_complex_collision_at_quarter():
    r_sub = constant_radius_throat_roots(0.15)
    assert r_sub["real_on_shell_wormhole_exists"] is True
    assert r_sub["k_sigma_minus"] < 0.0 < r_sub["k_sigma_plus"]
    assert r_sub["r_minus_br"] < r_sub["r_plus_charged_nariai"]

    r_eq = constant_radius_throat_roots(0.25)
    assert r_eq["real_on_shell_wormhole_exists"] is False
    assert r_eq["regime"] == "ultracold_nariai_flat_nonclosure"
    assert r_eq["flat_closure_deficit_at_quarter"] < -0.30
    assert abs(flat_throat_closure_deficit() - r_eq["flat_closure_deficit_at_quarter"]) < 1.0e-12

    r_sup = constant_radius_throat_roots(0.50)
    assert r_sup["real_on_shell_wormhole_exists"] is False
    assert r_sup["regime"] == "super_nariai_complex_annihilated"
    assert r_sup["r_sq_imag"] > 0.5


def test_super_nariai_rf_strict_monotonicity_no_inner_horizon():
    for lam in (0.35, 1.20):
        res = verify_super_nariai_monotonicity(lam)
        assert res["strictly_monotone_decreasing"] is True
        assert res["numerical_max_drf_dr"] <= res["analytic_sup_drf_dr"] + 1.0e-10
        assert res["all_masses_unique_cosmo_horizon"] is True


def test_varying_radius_annular_wormhole_time_reversal_and_nogo():
    scan = scan_varying_radius_annular_wormholes(
        lam_tilde_list=(0.4, 1.0, 1.8),
        q_eff_sq_list=(0.4, 0.75),
        mu_list=(-0.3, 0.0, 0.25),
        g0_list=(0.0, 0.6),
    )
    assert scan["configs_checked"] >= 18
    assert scan["time_reversal_pairs_verified"] >= 4
    assert scan["max_time_reversal_period_diff"] < 1.0e-6
    assert scan["max_time_reversal_angle_diff"] < 1.0e-6
    assert scan["disjoint_annular_wormholes_found"] == 0
    assert scan["nogo_verified"] is True


def test_no_cosmological_bolt_on_subnariai_extremal_wall():
    for lt, q2 in ((0.20, 0.75), (0.50, 0.50), (0.50, 0.0)):
        bolt = solve_cosmological_horizon_bolt(lt, q2)
        assert bolt["exists"] is False


def test_magnetic_cosmological_bolt_exists_near_cosmic_horizon():
    b_mag = solve_cosmological_horizon_bolt(1.8, 0.67)
    assert b_mag["exists"] is True
    assert b_mag["lambda_ds"] > LAMBDA_NARIAI_MAX
    assert b_mag["residual"] < 1.0e-10
    assert b_mag["corners_convex"] is True
    assert b_mag["I_weighted_over_Pw"] < -11.0

    b_neut = solve_cosmological_horizon_bolt(2.0, 0.0)
    assert b_neut["exists"] is True
    assert b_neut["residual"] < 1.0e-10
    assert b_neut["corners_convex"] is True


def test_hyperbolic_collar_min_area_and_constrained_super_nariai_shielding():
    col = solve_hyperbolic_collar_min_area()
    assert 2.5 < col["b_max"] < 3.1
    assert 1.5 < col["area_min_over_Rw2"] < 2.5
    assert col["v_min_at_bmax"] > 0.05
    assert abs(col["theta1_at_bmax"]) < 1.0e-7

    sw = run_super_nariai_shielding_sweep()
    assert 0.5 < sw["lambda_crit_constrained"] < 1.2
    by_lam = {round(r["lambda_ds"], 2): r for r in sw["sweep_rows"]}
    assert by_lam[0.16]["real_on_shell_wormhole_exists"] is True
    assert by_lam[0.16]["real_pure_em_crash_over_Pw"] > 1.9
    assert by_lam[0.25]["real_on_shell_wormhole_exists"] is False
    assert by_lam[2.50]["shielded_against_constrained_wormhole"] is True
    assert by_lam[2.50]["constrained_positivity_exp_over_Pw"] < -5.0


def test_subnariai_pure_em_rejected_vs_supernariai_dark_photon_shielded():
    cfg = WallConfig(P_coupling=25.0)
    cap_lt = solve_neutral_ds_cap_at_lam_tilde(0.5, cfg=cfg)
    col = solve_hyperbolic_collar_min_area(cfg=cfg, kappa=1.0)
    a_min = float(col["area_min_over_Rw2"])
    wh_off = [
        -constrained_offshell_wormhole_action_over_pw(2.5, 0.5, a_min, n_walls=n, cfg=cfg)
        for n in (2, 3, 4, 5)
    ]
    c_shield = emit_patch_certificate(
        "dark_photon_test",
        "Super-Nariai dark photon shielded",
        {"lambda_ds": 2.5, "lam_tilde": 0.5},
        cfg.P_coupling,
        [-float(cap_lt["I_cap_over_Pw"])] + wh_off,
        vacuum_stable=True,
        core_fits=True,
        mode_stable=True,
    )
    assert c_shield["status"] == "CERTIFIED_GRAVITATIONAL"
    assert c_shield["M1_ldlt"]["D_signs"] == [1, 1, 1]
    assert verify_patch_certificate(c_shield) is True


# =============================================================================
# v0.4 The Three Unexplored Infinities (York p->1/2 & inf, D->inf, Born-Infeld)
# =============================================================================

def test_york_p05_lhopital_bridge_analytic_continuity():
    sw = sweep_york_stiffness_infinity()
    rows = sw["pole_bridge_rows"]
    assert len(rows) == 5
    assert rows[2]["p_york"] == pytest.approx(0.5)
    assert rows[2]["used_lhopital_bridge"] is True
    assert sw["pole_second_diff_at_050"] < 1.0e-6
    assert abs(rows[0]["I1_over_P"] - rows[2]["I1_over_P"]) < 5.0e-4
    assert abs(rows[4]["I1_over_P"] - rows[2]["I1_over_P"]) < 5.0e-4


def test_york_dirichlet_bvp_p_to_500_rigid_wall_convergence():
    sw = sweep_york_stiffness_infinity()
    drows = sw["dirichlet_scaled_sweep"]
    assert drows[-1]["p_york"] == pytest.approx(500.0)
    assert drows[-1]["I1_dirichlet_asymp_err"] < 0.01
    assert drows[-1]["max_radial_dev"] < 5.0e-4
    assert 0.05 < drows[-1]["p_times_max_dev"] < 0.20
    assert drows[-1]["pure_em_crash_w7_over_P"] > 1.5
    bvp_direct = solve_dirichlet_bvp_general_p(100.0)
    assert bvp_direct["I1_dirichlet_asymp_err"] < 0.03


def test_dimensional_isomorphism_d_cap_matches_4d_peff_and_weyl_limit():
    sw = sweep_infinite_dimensions(dims=(4, 5, 8, 25, 100))
    rows = {r["D"]: r for r in sw["rows"]}
    for d in (4, 5, 8, 25, 100):
        assert rows[d]["isomorphism_abs_err"] < 1.0e-7
        assert rows[d]["pure_wormhole_crash_over_PD"] > 1.80
    weyl = sw["d_inf_weyl_limit"]
    assert weyl["p_eff_limit"] == pytest.approx(1.0 / 6.0)
    assert abs(rows[100]["I1_cap_over_PD"] - weyl["I1_inf_over_P"]) < 0.01


def test_infinite_dimensions_d9_kink_pinchoff_and_1_over_d_scaling():
    d8 = solve_d_dimensional_patch_vise(8)
    d9 = solve_d_dimensional_patch_vise(9)
    d25 = solve_d_dimensional_patch_vise(25)
    d100 = solve_d_dimensional_patch_vise(100)
    assert d8["convex_kink_window_exists"] is True
    assert d8["convex_window_width"] > 0.004
    assert d9["convex_kink_window_exists"] is False
    assert d25["convex_kink_window_exists"] is False
    for row in (d8, d9, d25, d100):
        assert row["horizonless_window_width"] > 0.0
        assert row["q2_nec_excluded"] is True
    assert 0.20 < d100["D_times_horizonless_width"] < 0.90


def test_born_infeld_wormhole_radius_and_throat_shutdown_at_half():
    for b in (0.55, 1.0, 3.0, 10.0):
        info = born_infeld_throat_and_masses(b)
        assert info["throat_exists"] is True
        assert info["R_wh"] == pytest.approx(math.sqrt(1.0 - 1.0 / (4.0 * b * b)), rel=1.0e-12)
        assert info["extremal_fp_err"] < 1.0e-13
    for b_off in (0.50, 0.48):
        off = born_infeld_throat_and_masses(b_off)
        assert off["throat_exists"] is False
        assert off["R_wh"] == 0.0


def test_born_infeld_point_geon_collapses_behind_horizon_for_b_gt_half():
    for b in (0.55, 1.0, 3.0, 10.0):
        info = born_infeld_throat_and_masses(b)
        assert info["f_point_at_0"] < 0.0
        assert info["M_self_point"] > info["M_ext_EBI"]
        assert info["point_geon_is_black_hole"] is True


def test_born_infeld_subextremal_core_monopole_rescues_ebi_wormhole():
    info = born_infeld_throat_and_masses(1.0)
    sol = solve_born_infeld_monopole_wall(1.0, 0.88 * float(info["M_ext_EBI"]))
    assert sol["rescues_ebi_wormhole"] is True
    assert sol["positivity_exp_over_Pw"] < -0.5
    assert sol["theta1"] > 0.0
    sw = sweep_born_infeld_field_ceiling(b_grid=(3.0, 1.0, 0.55))
    assert sw["shutdown_at_b048"]["throat_exists"] is False
    assert all(r["core_monopole_rescues"] for r in sw["rows"])


def test_three_infinities_flagship_certificates_verified():
    cfg = WallConfig(P_coupling=25.0)
    cap = solve_wall_closure_general_p(1.0 / 3.0, 0.0, 0.0, g1=cfg.g1, beta=cfg.beta, w_eta=cfg.w_eta)
    whs = [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]
    info = born_infeld_throat_and_masses(1.5)
    sol = solve_born_infeld_monopole_wall(1.5, 0.88 * float(info["M_ext_EBI"]), w_eta=cfg.w_eta)

    c_geon = emit_patch_certificate(
        "ebi_point_geon_b15",
        "Pure Born-Infeld point geon collapses behind horizon",
        {"b_bi": 1.5, "R_wh": info["R_wh"]},
        cfg.P_coupling,
        [-float(cap["I_weighted_over_P"])] + whs,
        vacuum_stable=True,
        core_fits=not info["point_geon_is_black_hole"],
        mode_stable=True,
    )
    c_core = emit_patch_certificate(
        "ebi_core_monopole_b15",
        "Sub-extremal finite-core EBI monopole rescues wormhole",
        {"b_bi": 1.5, "R_wh": info["R_wh"]},
        cfg.P_coupling,
        [-float(sol["I_weighted_over_Pw"])] + whs,
        vacuum_stable=True,
        core_fits=True,
        mode_stable=bool(sol["theta1"] > 0.0),
    )
    assert c_geon["status"] == "REJECTED_POSITIVITY_OR_STABILITY"
    assert c_geon["M1_ldlt"]["D_signs"] == [1, -1, 1]
    assert c_core["status"] == "CERTIFIED_GRAVITATIONAL"
    assert c_core["M1_ldlt"]["D_signs"] == [1, 1, 1]
    assert verify_patch_certificate(c_geon) is True
    assert verify_patch_certificate(c_core) is True


# =============================================================================
# v0.5 Bottom-Up r = 0 Building-Block Prototype & Black-Hole Bounce
# =============================================================================

def test_universal_16wall_bullseye_pinches_mass_to_subpercent_slot():
    bull = compute_universal_16wall_bullseye()
    assert bull["n_walls"] == 16
    assert bull["non_empty"] is True
    assert 0.816 < bull["M_floor_16"] < 0.818
    assert 0.824 < bull["M_ceil_16"] < 0.826
    assert bull["width_16"] < 0.0085
    assert bull["rel_half_width_pct"] < 0.55
    assert 0.81 < bull["r_min_all_16_at_bullseye"] < 0.83


def test_fuzzy_k1_rejected_vs_sharp_k12_phase_melting_passes_all_16_walls():
    c1 = phase_melting_mass_constant(1)
    c12 = phase_melting_mass_constant(12)
    fuzzy = solve_phase_melting_knot(c1 / 0.8206, k_steep=1, evaluate_16=True)
    sharp = solve_phase_melting_knot(c12 / 0.8206, k_steep=12, evaluate_16=True)
    assert fuzzy["horizonless"] is True
    assert fuzzy["wall_maxwell_dev"] > 0.30
    assert fuzzy["boundary_maxwell_clean"] is False
    assert sharp["horizonless"] is True
    assert sharp["nec_everywhere"] is True
    assert sharp["wall_maxwell_dev"] < 0.002
    assert sharp["boundary_maxwell_clean"] is True
    assert sharp["multipatch_16"]["multipatch_walls_passed"] == 16
    assert sharp["multipatch_16"]["min_theta1"] > 0.02
    assert sharp["multipatch_16"]["max_positivity_exp_over_P"] < -4.0


def test_overweight_m086_knot_passes_single_wall_but_rejected_by_16wall_vise():
    c12 = phase_melting_mass_constant(12)
    over = solve_phase_melting_knot(c12 / 0.860, k_steep=12, evaluate_16=True)
    mp = over["multipatch_16"]
    assert over["boundary_maxwell_clean"] is True
    assert mp["default_wall_passed"] is True
    assert mp["multipatch_walls_passed"] < 16
    assert mp["min_theta1"] < -0.05


def test_braided_su2_monopole_bvp_size_vs_horizon_dilemma():
    su2_lo = solve_braided_su2_knot(omega=0.80, gamma_h=0.50, evaluate_16=True)
    su2_hi = solve_braided_su2_knot(omega=1.08, gamma_h=0.50, evaluate_16=False)
    assert su2_lo["horizonless"] is True
    assert 0.815 < su2_lo["M_adm"] < 0.826
    assert su2_lo["W_at_wall"] > 0.75
    assert su2_lo["wall_maxwell_dev"] > 0.80
    assert su2_lo["boundary_maxwell_clean"] is False
    assert su2_hi["M_adm"] > 0.95
    assert su2_hi["W_at_wall"] > 0.60


def test_unconfined_spinning_fermi_matter_repelled_or_collapses():
    rep = verify_unconfined_fermi_repulsion()
    assert rep["rn_repulsive_everywhere_inside_wall"] is True
    assert rep["rn_max_fp_on_0_to_1"] < -0.3
    assert rep["rn_grav_well_radius_outside_wall"] > 1.2
    assert rep["all_unconfined_failed_compact_horizonless"] is True


def test_dirac_fermi_bag_lifts_light_core_into_16wall_certified_bullseye():
    bag = solve_dirac_fermi_bag_knot(a_mag=0.84, k_steep=12, rho_f0=7.5, b_bag=2.08, evaluate_16=True)
    assert bag["horizonless"] is True
    assert 0.20 < bag["R_bag"] < 0.35
    assert bag["bag_pressure_jump_err"] < 1.0e-9
    assert bag["M_mag_only"] < 0.80
    assert bag["M_fermi_bag"] > 0.025
    assert 0.8168 < bag["M_adm"] < 0.8245
    assert bag["boundary_maxwell_clean"] is True
    assert bag["multipatch_16"]["multipatch_walls_passed"] == 16
    assert bag["multipatch_16"]["min_theta1"] > 0.03


def test_overloaded_black_hole_core_bounces_to_regular_desitter_center():
    sw = sweep_overloaded_black_hole_bounce()
    assert sw["all_overloaded_cured_at_r0"] is True
    by_m = {round(r["M_adm"], 2): r for r in sw["rows"]}
    assert by_m[0.82]["has_black_hole_horizons"] is False
    assert by_m[1.25]["has_black_hole_horizons"] is True
    assert 0.40 < by_m[1.25]["r_inner_bounce"] < 0.60
    assert 1.90 < by_m[1.25]["r_outer_horizon"] < 2.15
    assert by_m[1.25]["f_at_0"] == pytest.approx(1.0)
    assert by_m[1.25]["kretschmann_at_0"] < 1000.0
    assert by_m[1.25]["kappa_inner_blueshift"] > 0.0


def test_tamper_forged_wall_maxwell_leak_and_multipatch_failure_caught():
    cfg = WallConfig(P_coupling=25.0)
    w82 = solve_wall_closure(0.8206, 1.0, cfg=cfg, n_samples=35)
    whs = [-wormhole_action_over_p(n, cfg) for n in (2, 3, 4, 5)]

    c_leak = emit_patch_certificate(
        "tamper_leak",
        "Fuzzy leak",
        {"beta": cfg.beta},
        cfg.P_coupling,
        [-float(w82["I_weighted_over_P"])] + whs,
        vacuum_stable=True,
        core_fits=False,
        mode_stable=True,
        extra_diagnostics={"wall_maxwell_dev": 0.338},
    )
    assert verify_patch_certificate(c_leak) is True
    forged_leak = copy.deepcopy(c_leak)
    forged_leak["gates"]["core_fits"] = True
    forged_leak["status"] = "CERTIFIED_GRAVITATIONAL"
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(_rehash(forged_leak))

    c_mp = emit_patch_certificate(
        "tamper_mp",
        "12/16 walls failed",
        {"beta": cfg.beta},
        cfg.P_coupling,
        [-float(w82["I_weighted_over_P"])] + whs,
        vacuum_stable=True,
        core_fits=True,
        mode_stable=False,
        extra_diagnostics={"multipatch_walls_passed": 12},
    )
    assert verify_patch_certificate(c_mp) is True
    forged_mp = copy.deepcopy(c_mp)
    forged_mp["gates"]["mode_stable"] = True
    forged_mp["status"] = "CERTIFIED_GRAVITATIONAL"
    with pytest.raises(CertificateTamperError):
        verify_patch_certificate(_rehash(forged_mp))


# =============================================================================
# v0.6 Real-Sky Dark-Matter Observatory Tests for Winner #1 Dark-Thread Knots
# =============================================================================

def test_dark_matter_fixed_force_to_gravity_ratio_theorem():
    ratio = force_to_gravity_ratio(0.82062)
    assert ratio == pytest.approx(1.0 / (0.82062 ** 2), rel=1.0e-12)
    assert 1.48 < ratio < 1.49
    for ed in (1.40, 1.0e-5, 1.0e-15, 1.0e-26):
        pt = winner1_knot_sky_point(ed)
        assert pt["force_to_gravity_ratio"] == pytest.approx(ratio, rel=1.0e-12)
        assert pt["sigma_over_m_bullet_cm2_g"] < 1.0e-10
        assert pt["sigma_over_m_dwarf_cm2_g"] < 1.0e-10


def test_dark_matter_planck_foam_floor_at_22_micrograms():
    sub = winner1_knot_sky_point(2.0)
    assert sub["gates"]["super_planckian_core"] is False
    assert sub["sky_viable_100pct_dm"] is False
    assert sub["status"] == "RULED_OUT_SUB_PLANCK_FOAM"

    ok_pt = winner1_knot_sky_point(1.40)
    assert ok_pt["gates"]["super_planckian_core"] is True
    assert ok_pt["sky_viable_100pct_dm"] is True
    assert ok_pt["M_knot_g"] > 2.21e-5
    assert ok_pt["earth_hits_per_yr"] > 1.0e13


def test_dark_matter_microlensing_and_galactic_walls_close_above_1e22g():
    # Small asteroid (10^18 g) survives inside sub-nanometer melted core!
    e_ast = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / 1.0e18
    ast = winner1_knot_sky_point(e_ast)
    assert ast["sky_viable_100pct_dm"] is True
    assert ast["status"] == "VIABLE_POLLEN_TO_ASTEROID_WINDOW"
    assert ast["R_core_nm"] < 1.0e-3

    # Moon-mass (~7.35e25 g) ruled out by star-twinkling microlensing
    e_moon = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / 7.35e25
    moon = winner1_knot_sky_point(e_moon)
    assert moon["gates"]["microlensing_ok"] is False
    assert moon["sky_viable_100pct_dm"] is False
    assert moon["status"] == "RULED_OUT_MICROLENSING_TWINKLE"

    # 1000 M_sun ruled out by galactic disk/wide-binary disruption
    e_giant = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / (1000.0 * 1.98847e33)
    giant = winner1_knot_sky_point(e_giant)
    assert giant["gates"]["galactic_dynamics_cmb_ok"] is False
    assert giant["sky_viable_100pct_dm"] is False
    assert giant["status"] == "RULED_OUT_GALACTIC_DISRUPTION"


def test_dark_matter_sky_sweep_window_span():
    sw = run_winner1_sky_sweep()
    vw = sw["viable_window"]
    assert 22.0 < vw["M_min_viable_ug"] < 22.3
    assert vw["M_max_viable_g"] == pytest.approx(1.0e22)
    assert 26.0 < vw["mass_decades_open"] < 27.0
    assert 7.0 < vw["R_core_max_nm"] < 7.6
    assert 0.0070 < vw["R_core_max_um"] < 0.0076
    assert len(sw["showcase"]) == 7


def test_dark_matter_big_bang_baking_cuts_asteroid_down_to_paperclip():
    # Asteroid-mass knot (10^22 g) melts far below inflation ceiling and overcloses via Kibble
    e_ast = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / 1.0e22
    ast = winner1_knot_sky_point(e_ast)
    assert ast["gates"]["big_bang_baking_ok"] is False
    assert ast["kibble_overclosure_ratio"] > 1.0e15
    assert ast["lambda_melt_gev"] < 1.0e12

    # Paperclip (1 g) and eyelash (104.5 ug) melt above the 1.6e16 GeV inflation ceiling
    e_1g = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / 1.0
    pt_1g = winner1_knot_sky_point(e_1g)
    assert pt_1g["gates"]["big_bang_baking_ok"] is True

    bull = compute_tightened_sky_bullseye(eps_leak=0.0)
    st1 = bull["stage1_big_bang_baking"]
    assert st1["nonempty"] is True
    assert 4.4 < st1["M_max_g"] < 4.6
    assert 5.2 < st1["decades_open"] < 5.4


def test_dark_matter_natural_gauge_grip_pins_eyelash_bullseye():
    twin = winner1_knot_sky_point(E_EM_HL)
    assert 104.0 < twin["M_knot_ug"] < 105.0
    assert twin["gates"]["natural_gauge_grip_ok"] is True
    assert twin["gates"]["big_bang_baking_ok"] is True
    assert twin["sky_viable_all_squeezes"] is True
    assert 0.4 < twin["bedroom_10m2_hits_per_yr"] < 0.6

    strong_pt = winner1_knot_sky_point(E_STRONG_MZ_HL)
    assert 25.5 < strong_pt["M_knot_ug"] < 26.5
    assert strong_pt["gates"]["natural_gauge_grip_ok"] is True

    bull = compute_tightened_sky_bullseye(eps_leak=0.0)
    assert bull["stage0_telescopes_only"]["decades_open"] > 26.5
    assert 5.2 < bull["stage1_big_bang_baking"]["decades_open"] < 5.4
    st2 = bull["stage2_natural_force_grip"]
    assert st2["nonempty"] is True
    assert 25.5 < st2["M_min_ug"] < 26.5
    assert 104.0 < st2["M_max_ug"] < 105.0
    assert 0.55 < st2["decades_open"] < 0.65
    assert 3.9 < st2["span_ratio"] < 4.2


def test_dark_matter_underground_leak_detectors_trim_pollen_edge():
    # Strictly sealed dark force leaves entire 26-105 ug eyelash bullseye open
    b0 = compute_tightened_sky_bullseye(eps_leak=0.0)
    assert b0["stage3_with_leak"]["nonempty"] is True
    assert 25.5 < b0["stage3_with_leak"]["M_min_ug"] < 26.5

    # Tiny leak (1e-6): LZ/XENONnT trims below ~32.2 ug, leaving 32.2-104.5 ug open!
    e_28ug = 0.82062 * math.sqrt(math.pi) * 2.176434e-5 / 28.0e-6
    pt_28 = winner1_knot_sky_point(e_28ug, eps_leak=1.0e-6)
    assert pt_28["gates"]["underground_leak_ok"] is False
    assert pt_28["sky_viable_all_squeezes"] is False

    pt_twin = winner1_knot_sky_point(E_EM_HL, eps_leak=1.0e-6)
    assert pt_twin["gates"]["underground_leak_ok"] is True
    assert pt_twin["sky_viable_all_squeezes"] is True

    b_tiny = compute_tightened_sky_bullseye(eps_leak=1.0e-6)
    st3 = b_tiny["stage3_with_leak"]
    assert st3["nonempty"] is True
    assert 31.5 < st3["M_min_ug"] < 33.0
    assert 104.0 < st3["M_max_ug"] < 105.0
    assert 3.1 < st3["span_ratio"] < 3.4

    # Large leak (1e-3): ancient mica rules out the eyelash bullseye (< 0.215 g)
    b_large = compute_tightened_sky_bullseye(eps_leak=1.0e-3)
    assert b_large["stage3_with_leak"]["nonempty"] is False
    assert b_large["leak_scenarios"]["large_leak_1e-3"]["without_normal_grip"]["nonempty"] is True
    assert 0.20 < b_large["leak_scenarios"]["large_leak_1e-3"]["without_normal_grip"]["M_min_g"] < 0.23


# =============================================================================
# v0.6+ Real-World Exam for Certified Winner #2 (`dirac_fermi_bag_knot`)
# =============================================================================

def test_winner2_fails_at_eyelash_scale_via_single_quantum_pauli_squeeze():
    vis = winner2_bag_sky_point(E_EM_HL, visible_sector=True, g_fermion=2)
    dark = winner2_bag_sky_point(E_EM_HL, visible_sector=False, g_fermion=2)

    # At ordinary electric grip (105 ug), 1 whole Dirac particle is >8x too energetic for the bag!
    assert 104.0 < vis["M_knot_ug"] < 106.0
    assert vis["N_fermions_tf"] < 0.35
    assert vis["quantum_overload_factor"] > 8.0
    assert vis["gates"]["quantum_pauli_fit_ok"] is False
    assert dark["gates"]["quantum_pauli_fit_ok"] is False
    assert dark["viable_as_100pct_dm"] is False

    # Visible sector is additionally crushed by MACRO and Rubakov-Callan pulsar heating
    assert vis["gates"]["visible_monopole_flux_ok"] is False
    assert vis["gates"]["neutron_star_catalysis_ok"] is False
    assert vis["flux_cm2_s_sr"] > 1.0e12 * 1.0e-27


def test_winner2_dark_nugget_window_opens_from_sand_grain_to_paperclip():
    cmp_res = compare_winner1_vs_winner2_real_world()
    win = cmp_res["winner2_dark_nugget_window"]

    # Opens at 300 ug (sand grain) where 1 whole particle fits, closes at 3.0 g (Big Bang baking)
    assert 295.0 < win["M_min_ug"] < 305.0
    assert 2.9 < win["M_max_g"] < 3.1
    assert 3.9 < win["decades_open"] < 4.1
    assert win["requires_weaker_than_light_force"] is True

    # Midpoint (1 mg sand grain, e ~ 0.0317) passes every dark-nugget gate with ~9 particles
    e_1mg = 0.8215812 * math.sqrt(math.pi) * 2.176434e-5 / 1.0e-3
    pt_1mg = winner2_bag_sky_point(e_1mg, visible_sector=False, g_fermion=2)
    assert pt_1mg["viable_as_100pct_dm"] is True
    assert pt_1mg["status"] == "VIABLE_DARK_MATTER_NUGGET"
    assert pt_1mg["N_fermions_tf"] > 5.0


def test_winner2_qcd_145mev_bag_lands_on_9km_stellar_quark_core():
    qcd = solve_winner2_qcd_nuclear_scale(b_qcd_14_mev=145.0, g_fermion=18)
    assert 9.0 < qcd["R_bag_km"] < 9.8
    assert 0.70 < qcd["M_bag_solar"] < 0.82
    assert 17.5 < qcd["M_tot_solar"] < 19.2
    assert 8.0e56 < qcd["N_baryons"] < 1.5e57
    assert qcd["B_gauss_at_r0"] > 8.0e17
    assert qcd["magnetar_ratio"] > 800.0


def test_winner1_vs_winner2_head_to_head_summary():
    res = compare_winner1_vs_winner2_real_world()
    assert res["winner1_dark_matter"]["survives_normal_force_grip"] is True
    assert res["winner2_at_eyelash_dark"]["viable_as_100pct_dm"] is False
    assert res["winner2_at_eyelash_visible"]["viable_as_100pct_dm"] is False
    assert 9.0 < res["winner2_qcd_nuclear_match"]["R_bag_km"] < 9.8


def test_winner2_single_bubble_matches_real_proton_charge_radius_and_ratios():
    ord_chk = solve_winner2_ordinary_matter_check(b_qcd_14_mev=145.0, alpha_s_bag=0.35)
    r1 = ord_chk["rung1_single_proton"]

    # Zero-parameter MIT Dirac 1s proton charge radius matches CODATA 0.8414 fm within 2%!
    assert 2.042 < r1["x0_dirac_root"] < 2.043
    assert 0.82 < r1["proton_charge_rms_pred_fm"] < 0.84
    assert r1["charge_radius_rel_err"] < 0.02

    # Spin-averaged nucleon mass, neutron/proton magnetic ratio, beta-decay g_A & negligible gravity
    assert abs(r1["M_spin_avg_pred_mev"] - r1["M_spin_avg_exp_mev"]) < 10.0
    assert r1["mu_n_over_mu_p_pred"] == pytest.approx(-2.0 / 3.0, rel=1.0e-12)
    assert 1.05 < r1["g_A_pred"] < 1.12
    assert r1["surface_gravity_compactness"] < 1.0e-38
    assert r1["needs_magnetic_cushion"] is False


def test_winner2_periodic_table_stability_prevents_atoms_melting_into_quark_blob():
    ord_chk = solve_winner2_ordinary_matter_check(b_qcd_14_mev=145.0, alpha_s_bag=0.35)
    r2 = ord_chk["rung2_periodic_table_stability"]

    # Merging (u,d) protons into one giant blob costs >60 MeV extra per nucleon -> atoms stay separate!
    assert r2["e_per_baryon_ud_alpha0_mev"] > r2["iron56_mev_per_nucleon"]
    assert r2["e_per_baryon_ud_qcd_mev"] > 990.0
    assert r2["barrier_vs_iron_mev"] > 60.0
    assert r2["barrier_vs_proton_mev"] > 50.0
    assert r2["separate_protons_and_atoms_stable"] is True


def test_winner2_seamless_bridge_from_single_proton_to_9km_star_core():
    ord_chk = solve_winner2_ordinary_matter_check(b_qcd_14_mev=145.0, alpha_s_bag=0.35)
    r3 = ord_chk["rung3_stellar_collapse_merger"]
    r4 = ord_chk["rung4_winner1_vs_winner2_split"]

    # At ~10^57 baryons (~1 Sun), gravitational squeeze overcomes the +64 MeV barrier -> 9.4 km core!
    assert 9.0 < r3["R_bag_km"] < 9.8
    assert r3["grav_binding_per_nucleon_mev"] > 65.0
    assert r3["overcomes_quark_blob_barrier"] is True
    assert r4["mass_ratio_w1_over_proton"] > 5.0e19


# =============================================================================
# v0.6+ The Rest of Nature's Menu (Electrons, Weak Decay, Neutrinos & 3 Copies)
# =============================================================================

def test_menu_electron_cotton_candy_cloud_and_anomaly_lock():
    res = solve_electron_outside_bag_check()
    sc = res["scales_fm"]
    cw = res["clean_wall_rule"]
    an = res["anomaly_lock"]

    # Electron wave sits 2.8e23x outside its electric-gravity throat & 62,892x wider than proton bag
    assert 385.0 < sc["lambda_compton_electron_fm"] < 387.0
    assert 52800.0 < sc["a_bohr_hydrogen_fm"] < 53000.0
    assert 62000.0 < sc["bohr_over_proton_ratio"] < 64000.0
    assert sc["compton_over_throat_ratio"] > 1.0e23
    assert sc["evades_compact_repulsion_nogo"] is True

    # Pure Abelian U(1) passes clean wall with zero color leak (no nuclear bag needed)
    assert cw["quarks_need_nuclear_bag"] is True
    assert cw["electron_needs_nuclear_bag"] is False
    assert cw["electron_wall_maxwell_nonabelian_dev"] == 0.0

    # Exact 4D quantum anomaly cancellation: protons (quarks alone) fail without electrons + neutrinos!
    assert an["su2_sq_u1_quarks"] == pytest.approx(+0.5, abs=1.0e-12)
    assert an["su2_sq_u1_leptons"] == pytest.approx(-0.5, abs=1.0e-12)
    assert abs(an["su2_sq_u1_total"]) < 1.0e-12
    assert an["u1_cubed_quarks"] == pytest.approx(-0.75, abs=1.0e-12)
    assert an["u1_cubed_leptons"] == pytest.approx(+0.75, abs=1.0e-12)
    assert abs(an["u1_cubed_total"]) < 1.0e-12
    assert abs(an["grav_sq_u1_total"]) < 1.0e-12
    assert abs(an["hydrogen_net_charge"]) < 1.0e-12
    assert an["quarks_alone_consistent"] is False
    assert an["quarks_require_electrons_and_neutrinos"] is True


def test_menu_three_forces_exhaustive_wall_classification():
    res = solve_three_forces_wall_classification()
    assert res["n_surviving_blueprints"] == 3
    assert set(res["surviving_force_blueprints"]) == {
        "open_abelian_u1",
        "yukawa_screened_weak_su2",
        "bag_sealed_strong_su3",
    }
    assert set(res["rejected_force_blueprints"]) == {
        "unscreened_braided_su2",
        "fuzzy_conformal_k1",
    }

    by_id = {p["id"]: p for p in res["patterns"]}
    assert by_id["unscreened_braided_su2"]["wall_leak_fraction"] > 0.80
    assert by_id["fuzzy_conformal_k1"]["wall_leak_fraction"] > 0.30
    assert by_id["open_abelian_u1"]["wall_leak_fraction"] < 0.002
    assert by_id["bag_sealed_strong_su3"]["wall_leak_fraction"] == 0.0

    wk = res["weak_force_details"]
    assert 0.0024 < wk["lambda_W_fm"] < 0.0025
    assert 340.0 < wk["proton_radius_over_lambda_W"] < 346.0
    assert -150.0 < wk["log10_weak_hair_at_proton_skin"] < -148.0
    assert wk["beta_decay_Q_mev"] > 0.75


def test_menu_neutrino_ghost_cross_section_and_dwarf_pauli_exclusion():
    res = solve_neutrino_pauli_and_ghost_check()
    gh = res["ghost_penetration"]
    dp = res["dwarf_galaxy_pauli_test"]

    # 1 MeV neutrinos fly through light-years of solid lead & have micrometer Compton waves
    assert 1.0e-45 < gh["sigma_weak_1mev_cm2"] < 1.0e-43
    assert gh["mean_free_path_lead_lightyears"] > 1.0
    assert 3.5 < gh["compton_wave_005ev_um"] < 4.5

    # Dwarf-galaxy Pauli packing demands >100 eV vs real neutrinos <0.12 eV -> cannot replace Winner #1 DM!
    assert 100.0 < dp["m_pauli_floor_ev"] < 110.0
    assert dp["mass_shortfall_factor"] > 2000.0
    assert dp["phase_space_overload_factor"] > 1.0e13
    assert dp["dm_fraction_max_pct"] < 1.5
    assert dp["can_replace_winner1_dark_matter"] is False


def test_menu_naive_bag_overtones_falsified_vs_three_family_vise():
    res = solve_three_generations_vise_and_gaps()
    ov = res["naive_radial_overtones_test"]
    vs = res["family_count_vise"]

    # Naive radial bag overtones grow linearly (~1 : 2.64 : 4.20) vs real e:mu:tau (~1 : 207 : 3477)
    assert ov["naive_radial_overtones_falsified"] is True
    assert 2.60 < ov["overtone_ratios"][1] < 2.68
    assert 4.15 < ov["overtone_ratios"][2] < 4.25
    assert 206.0 < ov["real_lepton_ratios"][1] < 208.0
    assert 3470.0 < ov["real_lepton_ratios"][2] < 3485.0
    assert ov["radiative_suppression_needed"] > 1.0e12

    # Two-sided consistency vise pins N_gen = 3 uniquely across N_gen = 1..10
    assert vs["unique_survivor_is_3"] is True
    assert vs["surviving_n_gen"] == [3]
    by_n = {row["N_gen"]: row for row in vs["sweep_rows"]}
    assert by_n[1]["cp_phases_ckm"] == 0 and by_n[1]["matter_antimatter_cp_ok"] is False
    assert by_n[2]["cp_phases_ckm"] == 0 and by_n[2]["matter_antimatter_cp_ok"] is False
    assert by_n[3]["cp_phases_ckm"] == 1 and by_n[3]["survives_all_gates"] is True
    assert by_n[4]["electroweak_vacuum_and_z_ok"] is False
    assert by_n[6]["sharp_bag_confinement_ok"] is False
    assert by_n[9]["qcd_beta0"] < 0.0 and by_n[9]["asymptotic_freedom_ok"] is False


def test_menu_honest_open_frontiers_explicitly_reported():
    audit = run_natures_menu_audit()
    mysteries = audit["three_generations"]["open_mysteries"]
    assert audit["three_generations"]["all_open_mysteries_flagged"] is True
    ids = {m["id"] for m in mysteries}
    assert ids == {"geometric_origin_of_3", "fermion_mass_hierarchy", "electroweak_hierarchy_246gev"}
    assert all(m["status"] == "OPEN_FRONTIER" for m in mysteries)


def test_campfire_ledge_traps_exact_three_seats_and_fourth_falls_off():
    res = solve_campfire_ledge_hypothesis_test()
    ld = res["ledge_bound_states"]
    assert ld["n_bound_seats"] == 3
    assert ld["seat4_falls_off_ledge"] is True
    assert ld["seat4_energy"] > 0.0
    assert abs(ld["first_five_energies"][0] - (-9.0)) < 5.0e-3
    assert abs(ld["first_five_energies"][1] - (-4.0)) < 5.0e-3
    assert abs(ld["first_five_energies"][2] - (-1.0)) < 5.0e-3


def test_campfire_ledge_kills_photon_flash_and_nails_quark_staircases():
    res = solve_campfire_ledge_hypothesis_test()
    ph = res["photon_vs_weak_hops"]
    ws = res["weight_staircases"]

    assert ph["zero_light_flash_ok"] is True
    assert ph["max_offdiag_photon_flash"] < 1.0e-14
    assert ph["weak_spark_hops_ok"] is True
    assert ph["min_offdiag_weak_hop"] > 1.0e-4

    assert ws["up_quarks_match_ok"] is True
    assert ws["up_quarks_max_rel_err"] < 0.03
    assert ws["down_quarks_match_ok"] is True
    assert ws["down_quarks_max_rel_err"] < 0.03


def test_campfire_ledge_exposes_honest_1d_muon_ceiling_and_ckm_crack():
    res = solve_campfire_ledge_hypothesis_test()
    ws = res["weight_staircases"]
    ckm = res["zero_knob_quark_mixing"]

    # Honest 1D crack #1: smooth 1D bench hits a Muon Ceiling around 112-153 vs real 206.8!
    assert ws["hits_1d_muon_ceiling"] is True
    assert 105.0 < ws["leptons_sym_sech2_pred"][1] < 120.0
    assert 115.0 < ws["leptons_chiral_sech2_pred"][1] < 130.0
    assert 145.0 < ws["leptons_gauss_pred"][1] < 160.0
    assert ws["best_1d_muon_ratio"] < 165.0

    # Honest 1D crack #2: zero-knob 1D quark mixing swaps V_us and V_cb hierarchy
    assert 0.02 < ckm["V_us_pred"] < 0.10
    assert 0.20 < ckm["V_cb_pred"] < 0.35
    assert ckm["ckm_12_vs_23_inverted_in_1d"] is True
    assert res["verdict"] == "PARTIAL_SUCCESS_1D_CEILING_FOUND"


# =============================================================================
# v0.6+ Black-Hole Inner-Horizon 'Traffic-Jam Booby Trap' Crash Tests
# =============================================================================

def test_booby_trap_unclamped_fixed_core_explodes_exponentially():
    res = simulate_knot_mass_inflation(m_adm=1.25, eps_pert=1.0e-12, price_power=12.0, v_max=65.0)
    assert res["kappa_inner_blueshift"] > 1.9
    assert res["fixed_core_explodes"] is True
    assert res["K_unclamped_final"] > 1.0e40
    assert 30.0 < res["v_melt_onset"] < 40.0


def test_booby_trap_phase_melting_ceiling_caps_spacetime_without_infinity():
    res = simulate_knot_mass_inflation(m_adm=1.25, eps_pert=1.0e-12, price_power=12.0, v_max=65.0)
    assert res["spacetime_survives_finite"] is True
    assert res["K_melted_final"] == pytest.approx(res["K_melt_ceiling"], rel=1.0e-12)
    assert res["gentle_tunnel_destroyed"] is True

    suite = run_black_hole_booby_trap_suite()
    assert suite["spacetime_survives"] is True
    assert suite["spaceship_survives"] is False
    assert suite["verdict"] == "SPACETIME_SURVIVES_AT_MELTING_WALL_BUT_SPACESHIP_VAPORIZED"


def test_booby_trap_10sun_black_hole_rips_protons_and_melts_in_submillisecond():
    st = solve_stellar_bh_millisecond_stopwatch(mass_solar=10.0, q_over_m=0.5, eps_pert=1.0e-12)
    assert 25.0 < st["r_outer_km"] < 30.0
    assert 1.5 < st["r_inner_km"] < 2.5
    assert 145.0 < st["decades_init_to_melt"] < 149.0
    assert 0.08 < st["t_proton_rip_ms"] < 0.14
    assert 0.16 < st["t_space_melts_caps_ms"] < 0.25
    assert st["protons_shredded_before_melt"] is True
    assert st["log10_K_melted"][-1] == pytest.approx(math.log10(st["K_melt_cm4"]), abs=1.0e-9)
    assert st["log10_K_unclamped"][-1] > math.log10(st["K_melt_cm4"]) + 50.0


def test_booby_trap_degenerate_zero_slope_bounce_cancels_blueshift_if_tuned():
    deg = check_degenerate_inner_horizon_tuning(eps_pert=1.0e-12, price_power=12.0)
    assert deg["kappa_inner_tuned"] == 0.0
    assert deg["relative_curvature_shift"] < 1.0e-11
    assert deg["exponential_blueshift_killed"] is True
    assert deg["requires_razor_edge_tuning"] is True


# =============================================================================
# v0.7 Peer-Review Audit: 4D (beta, g_1) Pinch-Off, Dark Plasma & Relic Channels
# =============================================================================

def test_v07_4d_pinch_off_boundary_proves_08206_grid_artifact_and_true_band():
    po = map_4d_pinch_off_boundary()
    probe = po["past_old_grid_probe_35_25"]
    band = po["gentle_wall_g1_1_crash_turnoff"]

    # Pushing one step past (3.5, 2.2) to (3.5, 2.5) pinches convex-kink window shut while wormhole still crashes!
    assert po["old_16wall_bullseye_was_grid_artifact"] is True
    assert 0.03 < po["old_grid_corner_margin_g1_at_35"] < 0.06
    assert probe["pinched_shut"] is True
    assert probe["window_width"] < -0.04
    assert probe["crash_over_P"] > 1.4

    # True grid-independent gentle-wall band (up to wormhole-crash turnoff at beta ~ 4.75)
    assert 4.70 < band["beta_crash_max"] < 4.82
    assert 0.845 < band["M_nec_floor"] < 0.860
    assert 0.950 < band["M_kink_ceiling"] < 0.965
    assert band["true_gentle_band_width"] > 0.09


def test_v07_winner1_survives_bullet_cluster_warm_two_stream_and_weibel_plasma():
    pl = evaluate_winner1_dark_plasma_instability(m_hat=0.82062)
    assert pl["independent_of_e_dark_and_mass"] is True
    assert 1.21 < pl["omega_p_over_omega_jeans"] < 1.23
    assert pl["survives_bullet_plasma_test"] is True

    bc = pl["bullet_core"]
    ba = pl["bullet_avg"]
    assert bc["two_stream_warm_efolds"] < 1.0
    assert ba["two_stream_warm_efolds"] < 1.0
    assert bc["weibel_efolds"] < 0.05
    assert ba["weibel_efolds"] < 0.05

    scr = pl["optional_ultralight_screening"]
    assert scr["planck_wall_unaffected"] is True
    assert scr["m_times_R_wall_planck"] < 1.0e-50


def test_v07_winner1_relic_production_rules_out_adiabatic_grav_and_certifies_kibble_and_pbh():
    rel = evaluate_winner1_relic_production_channels(e_dark=E_EM_HL, m_hat=0.82062)
    ch = rel["channels"]

    # Honest kill: adiabatic inflationary gravitational production is exponentially dead at 105 ug!
    assert ch["adiabatic_inflationary_gravitational"]["viable"] is False
    assert ch["adiabatic_inflationary_gravitational"]["M_over_H_inf"] > 5.0e5

    # Two viable production channels hitting Omega_DM h^2 = 0.120:
    assert ch["late_inflation_kibble_dilution"]["viable"] is True
    assert 15.0 < ch["late_inflation_kibble_dilution"]["N_efolds_before_end"] < 30.0
    assert ch["evaporated_ultralight_pbh_remnants"]["viable"] is True
    assert ch["evaporated_ultralight_pbh_remnants"]["all_bbn_safe"] is True


def test_v07_true_subextremal_band_keeps_winner1_at_eyelash_scale():
    po = map_4d_pinch_off_boundary()
    lo_hat, hi_hat = po["gentle_wall_g1_1_crash_turnoff"]["true_subextremal_band"]
    rel = evaluate_winner1_relic_production_channels(e_dark=E_EM_HL, true_m_hat_band=(lo_hat, hi_hat))
    tb = rel["true_gentle_band_impact"]
    assert tb["stays_at_eyelash_scale"] is True
    assert 105.0 < tb["M_knot_band_ug"][0] < 112.0
    assert 118.0 < tb["M_knot_band_ug"][1] < 126.0
    assert 1.05 < tb["force_ratio_band"][0] < tb["force_ratio_band"][1] < 1.42


# =============================================================================
# v0.8 Reflex-Corner Saddle Stability, 1-Loop Prefactors & 64 pc / PBH Fixes
# =============================================================================

def test_v08_reflex_corner_monopole_saddles_mode_stable_and_rescue_positivity():
    res = audit_reflex_corner_monopole_saddles(
        masses=(0.85, 0.88, 0.90, 0.92, 0.95, 0.98),
        beta=3.5,
        g1=2.5,
        w_eta=5.5,
        n_grid=51,
    )
    assert res["all_reflex_corners"] is True
    assert res["all_wick_hessian_pd"] is True
    assert res["all_canonical_convex"] is True
    assert res["all_nec_positive"] is True
    assert res["all_rescue_stieltjes_positivity"] is True
    assert res["min_eig_across_band"] > 1.0
    assert res["max_two_I_knot_minus_I2"] < -2.5
    assert res["verdict"] == "REFLEX_CORNER_SADDLES_MODE_STABLE_AND_RESCUE_POSITIVITY"
    for row in res["rows"]:
        assert row["theta1"] < -0.20
        assert row["cholesky_certified"] is True
        assert row["C0_signs"] == [1, 1, 1]
        assert row["M1_signs"] == [1, 1, 1]


def test_v08_one_loop_prefactors_and_o10_perturbations_preserve_crash_and_rescue():
    cfg = WallConfig(beta=3.1, g1=1.0, g_bar=0.0, w_eta=5.5, P_coupling=25.0)
    cap = solve_wall_closure(0.0, 0.0, cfg=cfg)
    mono = solve_wall_closure(0.85, 1.0, cfg=cfg)
    res = audit_one_loop_prefactor_robustness(
        cap["I_weighted_over_P"],
        mono["I_weighted_over_P"],
        p_coupling=25.0,
        w_eta=5.5,
    )
    assert res["pure_em_crash_survives_all"] is True
    assert res["monopole_rescue_survives_all"] is True
    # Confirm we explicitly broke N_2 * N_4 = N_3^2 in both directions by O(10)-O(100)
    ratios = [r["N2_N4_over_N3_sq"] for r in res["rows"]]
    assert min(ratios) <= 0.011
    assert max(ratios) >= 99.0
    for row in res["rows"]:
        assert row["pure_em_M1_signs"] == [1, -1, 1]
        assert row["monopole_C0_signs"] == [1, 1, 1]
        assert row["monopole_M1_signs"] == [1, 1, 1]


def test_v08_dark_plasma_64pc_neutrality_dual_electric_and_pbh_poisson_accretion():
    pl = evaluate_winner1_dark_plasma_instability(m_hat=0.82062)
    scr = pl["optional_ultralight_screening"]
    # Exact screening length for m_gammaD = 1e-25 eV is ~63.95 pc (~64 pc), NOT 6.4 pc!
    assert 63.5 < scr["screening_length_pc"] < 64.5
    assert 4.7e-53 < scr["m_times_R_wall_planck"] < 4.9e-53
    assert scr["preferred_screened_realization"] == "electric_magnetic_dual_dark_electric_knot"
    assert "flux tubes" in scr["abelian_higgs_monopole_flux_tube_caveat"]
    assert pl["charge_neutrality_requirement"]["equal_50_50_population_required"] is True

    rel = evaluate_winner1_relic_production_channels(e_dark=E_EM_HL, m_hat=0.82062)
    pbh = rel["channels"]["evaporated_ultralight_pbh_remnants"]
    assert pbh["requires_monopole_accretion_poisson_sqrt_N"] is True
    assert pbh["naturally_produces_50_50_neutrality"] is True


# =============================================================================
# v0.9 Underground Lab Target Card (JUNO, LZ/XENONnT, Paleo, Windchime)
# =============================================================================

def test_v09_local_knot_kinematics_spacing_and_earth_transparency():
    kin = compute_local_knot_kinematics(m_min_ug=108.6, m_max_ug=127.4, rho_dm_gev_cm3=0.30, v0_kms=220.0, v_mean_kms=260.0)
    assert kin["bethe_bloch_invalid"] is True
    assert 0.10 < kin["v_over_v_bohr"] < 0.14
    assert 58.0 < kin["at_M_min"]["mean_spacing_km"] < 60.0
    assert 59.5 < kin["at_M_mid"]["mean_spacing_km"] < 61.5
    assert 61.0 < kin["at_M_max"]["mean_spacing_km"] < 63.0
    assert 0.033 < kin["at_M_max"]["phi_earth_m2_yr"] < kin["at_M_min"]["phi_earth_m2_yr"] < 0.042
    assert kin["earth_transparent_4pi"] is True
    assert kin["earth_diameter_max_energy_loss_frac_at_eps1"] < 1.0e-4


def test_v09_low_velocity_stopping_power_branch_a_and_branch_b_benchmarks():
    # At eps = 1, v = 260 km/s (beta = 8.67e-4):
    # Branch A matches NIST slow-proton regime (~100-170 MeV/cm in CH2); Branch B matches Ahlen-Kinoshita (~15-55 MeV/cm)
    ch2_1 = compute_low_velocity_stopping_power("ch2_scint", 1.0, v_kms=260.0)
    lxe_1 = compute_low_velocity_stopping_power("lxe", 1.0, v_kms=260.0)
    mica_1 = compute_low_velocity_stopping_power("mica", 1.0, v_kms=260.0)

    assert 80.0 < ch2_1["branch_a_dual_electric"]["dE_dx_elec_mev_cm"] < 160.0
    assert 120.0 < ch2_1["branch_a_dual_electric"]["dE_dx_nuc_mev_cm"] < 210.0
    assert 15.0 < ch2_1["branch_b_dark_magnetic"]["dE_dx_ak_elec_mev_cm"] < 35.0
    assert lxe_1["branch_a_dual_electric"]["dE_dx_nuc_mev_cm"] > 5.0 * lxe_1["branch_a_dual_electric"]["dE_dx_elec_mev_cm"]
    assert mica_1["branch_a_dual_electric"]["dE_dx_nuc_mev_cm"] < 600.0  # far below 6,800 MeV/cm classic etch gate!

    # Quadratic eps^2 scaling in perturbative small-eps regime (eps = 1e-4 vs 1e-6 -> exact 10^4 ratio)
    s4 = compute_low_velocity_stopping_power("ch2_scint", 1.0e-4, v_kms=260.0)
    s6 = compute_low_velocity_stopping_power("ch2_scint", 1.0e-6, v_kms=260.0)
    assert s4["branch_a_dual_electric"]["dE_dx_elec_mev_cm"] / s6["branch_a_dual_electric"]["dE_dx_elec_mev_cm"] == pytest.approx(1.0e4, rel=1.0e-2)
    assert s4["branch_b_dark_magnetic"]["dE_dx_ak_elec_mev_cm"] / s6["branch_b_dark_magnetic"]["dE_dx_ak_elec_mev_cm"] == pytest.approx(1.0e4, rel=1.0e-9)
    assert s4["branch_b_dark_magnetic"]["drell_level_crossing_active"] is False


def test_v09_underground_target_card_juno_tpc_paleo_and_windchime_thresholds():
    card = build_underground_lab_target_card()
    by_id = card["by_id"]

    # JUNO actively falsifies both branches in 5 yr (> 165 transits, ~91 us dead-straight slow track)
    juno = by_id["juno"]
    assert 980.0 < juno["A_proj_m2"] < 988.0
    assert juno["clears_2p3_across_full_band"] is True
    assert juno["expected_transits_range"][0] > 165.0
    assert 85.0 < juno["transit_time_us"] < 96.0
    assert 8.0e-4 < juno["eps_min_branch_a"] < 2.0e-3
    assert 3.0e-3 < juno["eps_min_branch_b_ak"] < 7.0e-3

    # LZ/XENONnT inner TPC is flux-limited in 5 yr (< 2.3 transits), water veto is sub-Cherenkov blind
    tpc = by_id["lz_xenonnt_inner_tpc"]
    assert tpc["clears_2p3_at_midpoint"] is False
    assert tpc["expected_transits_range"][1] < 0.5
    assert tpc["eps_min_branch_a"] is None
    assert 5.0e-4 < tpc["eps_energy_only_branch_a"] < 1.0e-3
    assert by_id["lz_xenonnt_water_veto"]["clears_2p3_across_full_band"] is True
    assert by_id["lz_xenonnt_water_veto"]["eps_min_branch_a"] is None

    # Paleo: huge 500 Myr flux, classic etch blind for eps <= 0.1, modern nano-track active for Branch A
    assert by_id["paleo_mica_classic_etch"]["expected_transits_range"][0] > 8.0e4
    assert by_id["paleo_mica_classic_etch"]["eps_min_branch_a"] is None
    assert 5.0e-3 < by_id["paleo_nano_recoil_chain"]["eps_min_branch_a"] < 2.0e-2
    assert by_id["paleo_nano_recoil_chain"]["eps_min_branch_b_ak"] is None

    # Windchime 1 m^3: flux-limited for 5 yr direct hits, exact eps = 0 impulse at b = 1 cm
    wc = by_id["windchime_1m3"]
    assert wc["clears_2p3_at_midpoint"] is False
    assert 2.8 < wc["cube_side_m_for_90cl_5yr"] < 3.2
    imp = card["windchime_impulse_b1cm"]["at_M_mid"]
    assert 5.5e-19 < imp["delta_v_cms"] < 6.6e-19
    assert 35.0 < imp["t_flyby_ns"] < 42.0


def test_v091_juno_conservative_nuclear_only_and_dirac_string_caveat():
    card = build_underground_lab_target_card()
    kin = card["kinematics"]
    # Max elastic electron transfer at v = 260 km/s is ~0.77 eV (< ~3.5-4.5 eV organic scintillator gap)
    assert 0.75 < kin["max_elastic_electron_transfer_ev"] < 0.80
    assert kin["max_elastic_electron_transfer_ev"] < 3.5

    juno_opt = card["by_id"]["juno"]
    juno_cons = card["by_id"]["juno_conservative"]
    assert "Optimistic" in juno_opt["name"]
    assert juno_cons["clears_2p3_across_full_band"] is True
    assert juno_cons["pmt_dark_hits_over_transit"] > 40000.0
    assert 1.65e-2 < juno_cons["Z1_min_branch_a"] < 1.80e-2
    assert juno_cons["eps_min_branch_a"] == pytest.approx(juno_cons["Z1_min_branch_a"])
    assert juno_cons["eps_min_branch_b_ak"] is None

    stop = compute_low_velocity_stopping_power("ch2_scint", 1.0e-3, v_kms=260.0)
    caveat = stop["branch_b_dark_magnetic"]["dirac_string_quantization_caveat"]
    assert "Dirac" in caveat and "Branch A" in caveat


# =============================================================================
# v1.0.0 Publication Polish (Continuum Hessian, P=17.13, Z_1 Portal & CH2 Split)
# =============================================================================

def test_v100_publication_polish_continuum_hessian_p17_z1_portal_and_species_quench():
    # 1. Continuum-normalized Wick Hessian -H_face / du converges across n_grid=51 vs 101 at M=0.90
    cfg35 = WallConfig(beta=3.5, g1=2.5, g_bar=0.0, w_eta=5.5, P_coupling=25.0)
    h51 = certify_conformal_wall_hessian(0.90, 1.0, cfg=cfg35, n_grid=51)
    h101 = certify_conformal_wall_hessian(0.90, 1.0, cfg=cfg35, n_grid=101)
    assert h51["continuum_normalized"] is True and h101["continuum_normalized"] is True
    assert 35.0 < h51["min_eig_wick_hessian"] < 43.0
    rel_diff = abs(h51["min_eig_wick_hessian"] - h101["min_eig_wick_hessian"]) / h101["min_eig_wick_hessian"]
    assert rel_diff < 0.02
    assert "ell >= 2" in h51["scope_caveat"]

    # 2. 260-digit Stieltjes crash & rescue survive at benchmark e_D = e_EM coupling P_0 = 1/(8*alpha_EM) = 17.13
    p0_bench = 1.0 / (8.0 * (1.0 / 137.035999084))
    cfg_bench = WallConfig(beta=3.1, g1=1.0, g_bar=0.0, w_eta=5.5, P_coupling=p0_bench)
    cap_b = solve_wall_closure(0.0, 0.0, cfg=cfg_bench)
    mono_b = solve_wall_closure(0.85, 1.0, cfg=cfg_bench)
    pref_b = audit_one_loop_prefactor_robustness(
        cap_b["I_weighted_over_P"], mono_b["I_weighted_over_P"], p_coupling=p0_bench, w_eta=5.5
    )
    assert pref_b["pure_em_crash_survives_all"] is True
    assert pref_b["monopole_rescue_survives_all"] is True

    # 3. Branch A Z_1 portal mappings (Witten theta/(2*pi) & strongly coupled dual electric 68.5*eps_kin)
    card = build_underground_lab_target_card()
    by_id = card["by_id"]
    juno_opt = by_id["juno"]
    juno_cons = by_id["juno_conservative"]
    od = by_id["lz_gdls_outer_detector"]
    paleo_nano = by_id["paleo_nano_recoil_chain"]

    assert 127.3 < card["kinematics"]["at_M_max"]["M_ug"] < 127.5
    assert 1.15e-3 < juno_opt["Z1_min_branch_a"] < 1.35e-3
    assert 1.65e-2 < juno_cons["Z1_min_branch_a"] < 1.80e-2
    assert 2.55e-3 < od["Z1_min_branch_a"] < 2.85e-3
    assert juno_cons["theta_witten_min_branch_a"] == pytest.approx(2.0 * math.pi * juno_cons["Z1_min_branch_a"])
    assert juno_cons["Z1_min_branch_a"] / juno_cons["eps_kin_dual_min_branch_a"] == pytest.approx(68.518, rel=1e-3)
    assert paleo_nano["slab_area_cm2"] == 100.0
    assert paleo_nano["A_proj_m2"] == pytest.approx(50.0e-4)

    # 4. Dual electric alpha_D^dual ~ 34.3 strong-coupling caveat & PBH sub-dominant Channel 2 refinement
    pl = evaluate_winner1_dark_plasma_instability(m_hat=0.905)
    assert 34.0 < pl["optional_ultralight_screening"]["dual_electric_alpha_D"] < 34.5
    rel = evaluate_winner1_relic_production_channels(e_dark=E_EM_HL)
    pbh = rel["channels"]["evaporated_ultralight_pbh_remnants"]
    assert "Channel 2" in pbh["charging_mechanism"]
    assert "extremal RN" in pbh["multi_charge_remnant_note"]
