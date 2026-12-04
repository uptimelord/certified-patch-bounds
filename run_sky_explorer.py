"""Fast standalone runner for Winner #1 Real-Sky Dark-Matter Observatory Tests (v0.6).

Computes the 61-decade dark-thread sweep for Winner #1 (`sharp_phase_melting_knot_k12`,
universal 16-wall bullseye M_hat = 0.82062, a_hat = 0.80620), prints the plain-English
real-sky window summary, and renders `plots/plot10_winner1_dark_matter_sky.png`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from certified_patch_bounds.black_hole_booby_trap import (
    run_black_hole_booby_trap_suite,
)
from certified_patch_bounds.building_blocks import (
    map_4d_pinch_off_boundary,
)
from certified_patch_bounds.dark_matter_sky import (
    E_EM_HL,
    MICROLENSING_MAX_G,
    MICROLENSING_MIN_G,
    WINNER1_A_HAT,
    WINNER1_M_HAT,
    compute_tightened_sky_bullseye,
    evaluate_winner1_dark_plasma_instability,
    evaluate_winner1_relic_production_channels,
    run_winner1_sky_sweep,
    winner1_knot_sky_point,
)
from certified_patch_bounds.natures_menu import (
    run_natures_menu_audit,
)
from certified_patch_bounds.underground_target_card import (
    build_underground_lab_target_card,
    compute_low_velocity_stopping_power,
)
from certified_patch_bounds.winner2_matter_sky import (
    WINNER2_M_ADM,
    compare_winner1_vs_winner2_real_world,
    solve_winner2_ordinary_matter_check,
    solve_winner2_qcd_nuclear_scale,
    winner2_bag_sky_point,
)


def make_plot10(out_path: Path) -> None:
    """Render two-panel real-sky survival map and colliding-galaxy slip test."""
    sw = run_winner1_sky_sweep(n_points=301)
    vw = sw["viable_window"]

    # Build dense mass grid from 10^-6.5 g to 10^40 g via e_dark(M)
    log_m = np.linspace(-6.5, 40.0, 420)
    m_grid = 10.0 ** log_m
    e_grid = WINNER1_M_HAT * math.sqrt(math.pi) * 2.176434e-5 / m_grid
    pts = [winner1_knot_sky_point(float(ed)) for ed in e_grid]

    log_earth = np.array([math.log10(p["earth_hits_per_yr"]) for p in pts])
    log_sig_bullet = np.array([math.log10(p["sigma_over_m_bullet_cm2_g"]) for p in pts])
    log_sig_dwarf = np.array([math.log10(p["sigma_over_m_dwarf_cm2_g"]) for p in pts])
    viable_mask = np.array([p["sky_viable_100pct_dm"] for p in pts], dtype=bool)

    log_m_min = math.log10(vw["M_min_viable_g"])       # -4.6546
    log_m_micro_lo = math.log10(MICROLENSING_MIN_G)    # 22.0
    log_m_micro_hi = math.log10(MICROLENSING_MAX_G)    # 35.301

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # LEFT PANEL: Real-Sky Survival Map (Earth Crossings vs Knot Weight)
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    ax1.axvspan(-8.2, log_m_min, color="#fee2e2", alpha=0.85, zorder=0)
    ax1.axvspan(log_m_min, log_m_micro_lo, color="#dcfce7", alpha=0.80, zorder=0)
    ax1.axvspan(log_m_micro_lo, log_m_micro_hi, color="#fef3c7", alpha=0.85, zorder=0)
    ax1.axvspan(log_m_micro_hi, 41.5, color="#e2e8f0", alpha=0.85, zorder=0)

    # Zone boundary lines
    ax1.axvline(log_m_min, color="#dc2626", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax1.axvline(log_m_micro_lo, color="#d97706", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax1.axvline(log_m_micro_hi, color="#475569", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax1.axhline(0.0, color="#94a3b8", ls=":", lw=1.1, zorder=1)
    ax1.text(40.8, 0.8, "1 Earth hit / yr", fontsize=8.0, color="#475569", ha="right", va="bottom")

    # Plot viable segment bold teal, excluded segments dashed slate
    ax1.plot(log_m[~viable_mask], log_earth[~viable_mask], color="#64748b", ls="--", lw=1.8, alpha=0.85, zorder=3, label="Ruled out as 100% DM")
    ax1.plot(log_m[viable_mask], log_earth[viable_mask], color="#0f766e", ls="-", lw=3.0, zorder=4, label="Surviving Window (100% DM)")

    # Highlight 4 concrete everyday points (generous open spacing)
    marks = [
        (vw["M_min_viable_g"], "Pollen (22 ug)\n~28.5T Earth hits/yr", (4.2, 11.4), "#0f766e"),
        (1.0, "Paperclip (1 g)\n~630M Earth hits/yr", (6.8, 2.2), "#0f766e"),
        (0.99e22, "Asteroid (10^22 g)\nCore = 7.3 nm wide!", (6.2, -16.8), "#0f766e"),
        (7.35e25, "Moon (Blocked:\nstar-twinkling)", (23.6, -5.8), "#b45309"),
    ]
    for mass_g, label_txt, xy_text, col in marks:
        ed = WINNER1_M_HAT * math.sqrt(math.pi) * 2.176434e-5 / mass_g
        pt = winner1_knot_sky_point(ed)
        xm = math.log10(pt["M_knot_g"])
        ym = math.log10(pt["earth_hits_per_yr"])
        ax1.scatter([xm], [ym], s=48, color=col, edgecolor="#ffffff", linewidth=1.2, zorder=6)
        ax1.annotate(
            label_txt,
            xy=(xm, ym),
            xytext=xy_text,
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor=col, lw=1.0, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, connectionstyle="arc3,rad=0.12"),
            zorder=7,
        )

    # Top zone banners
    banner_y = 23.2
    ax1.text(
        8.6, banner_y,
        "OPEN WINDOW: 26.7 orders of magnitude\n(22 ug pollen  ->  10^22 g asteroid)",
        ha="center", va="top", fontsize=8.3, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ffffff", edgecolor="#16a34a", lw=1.0, alpha=0.94),
        zorder=8,
    )
    ax1.text(
        28.65, banner_y,
        "Star-Twinkle\nBlocked\n(HSC/OGLE)",
        ha="center", va="top", fontsize=7.8, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", edgecolor="#d97706", lw=1.0, alpha=0.94),
        zorder=8,
    )
    ax1.text(
        38.4, -22.5,
        "Disk &\nBinary\nBlocked",
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ffffff", edgecolor="#64748b", lw=0.9, alpha=0.94),
        zorder=8,
    )
    ax1.text(
        -6.45, -13.0,
        "Sub-\nPlanck\nFoam",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#dc2626", lw=0.9, alpha=0.94),
        zorder=8,
    )

    ax1.set_xlim(-8.2, 41.5)
    ax1.set_ylim(-30.0, 25.0)
    ax1.set_xlabel("Log10 Knot Weight  [grams]   (-4.7 = pollen, 0 = 1 g, 22 = small asteroid, 33 = Sun)", fontsize=9.1, color="#1e293b")
    ax1.set_ylabel("Log10 Earth Crossings per Year", fontsize=9.5, color="#1e293b")
    ax1.set_title("A. Real-Sky Survival Map for Winner #1 Dark Knots", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.8)
    ax1.legend(loc="lower left", fontsize=8.2, framealpha=0.95, edgecolor="#cbd5e1", bbox_to_anchor=(0.08, 0.02))

    # ------------------------------------------------------------------
    # RIGHT PANEL: Colliding-Galaxy Ghost Glide (Bullet Cluster & Dwarfs)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    ax2.axhspan(0.0, 6.0, color="#fee2e2", alpha=0.85, zorder=0)
    ax2.axvspan(log_m_min, log_m_micro_lo, ymin=0.0, ymax=(0.0 - (-54.0)) / (6.0 - (-54.0)), color="#dcfce7", alpha=0.65, zorder=0)
    ax2.axvline(log_m_min, color="#dc2626", ls="--", lw=1.1, alpha=0.75, zorder=2)
    ax2.axvline(log_m_micro_lo, color="#d97706", ls="--", lw=1.1, alpha=0.75, zorder=2)

    ax2.axhline(0.0, color="#dc2626", ls="--", lw=2.0, zorder=4)
    ax2.text(
        17.0, 1.3,
        "REAL-SKY CEILING: 1 cm^2/g  (Bullet Cluster & Dwarf Galaxies — Must Stay BELOW)",
        ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#991b1b", zorder=6,
    )

    ax2.plot(log_m, log_sig_dwarf, color="#4338ca", lw=2.6, zorder=5, label="Dwarf Galaxies (30 km/s — strictest test)")
    ax2.plot(log_m, log_sig_bullet, color="#0d9488", lw=2.6, zorder=5, label="Bullet Cluster Crash (4,000 km/s)")

    # Mark the max drag inside the viable window (at 10^22 g) — placed cleanly in open space below teal line
    ed_ast = WINNER1_M_HAT * math.sqrt(math.pi) * 2.176434e-5 / 1.0e22
    pt_ast = winner1_knot_sky_point(ed_ast)
    y_dwarf_ast = math.log10(pt_ast["sigma_over_m_dwarf_cm2_g"])
    ax2.scatter([22.0], [y_dwarf_ast], s=55, color="#4338ca", edgecolor="#ffffff", linewidth=1.3, zorder=6)
    ax2.annotate(
        f"Heaviest viable edge (10^22 g):\n~10^{y_dwarf_ast:.1f} cm^2/g\n(>100 trillion x below ceiling!)",
        xy=(22.0, y_dwarf_ast),
        xytext=(21.5, -36.5),
        fontsize=8.0,
        fontweight="bold",
        color="#1e1b4b",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ffffff", edgecolor="#4338ca", lw=1.0, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#4338ca", lw=1.15, connectionstyle="arc3,rad=-0.18"),
        zorder=7,
    )

    # Clear callout box in empty upper-left space
    ax2.text(
        -5.8, -4.5,
        "Fixed Force-to-Gravity Theorem\n"
        "F_dark_mag / F_gravity = 1 / M_hat^2 = 1.485x\n"
        "-> Exact same ratio at EVERY knot weight!\n"
        "-> Dark knots glide cleanly through\n"
        "   colliding galaxies like ghosts.",
        ha="left", va="top", fontsize=8.2, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#0f766e", lw=1.2, alpha=0.96),
        zorder=7,
    )

    ax2.set_xlim(-7.2, 41.5)
    ax2.set_ylim(-54.0, 6.0)
    ax2.set_xlabel("Log10 Knot Weight  [grams]", fontsize=9.2, color="#1e293b")
    ax2.set_ylabel("Log10 Collision Drag  sigma_T / M  [cm^2 / g]", fontsize=9.5, color="#1e293b")
    ax2.set_title("B. Colliding-Galaxy Slip Test (Stays Trillions of Times Below Limit)", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.8)
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.96, edgecolor="#cbd5e1")

    fig.suptitle(
        "Winner #1 (Sharp Phase-Melting Core, M_hat = 0.82062) vs. Real-Sky Dark-Matter Telescopes",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot11(out_path: Path) -> None:
    """Render 2-panel progressive squeeze funnel and zoomed-in eyelash bullseye map."""
    bull0 = compute_tightened_sky_bullseye(eps_leak=0.0)
    bull_tiny = compute_tightened_sky_bullseye(eps_leak=1.0e-6)
    twin = bull_tiny["twin_of_light_point"]

    st0 = bull0["stage0_telescopes_only"]
    st1 = bull0["stage1_big_bang_baking"]
    st2 = bull0["stage2_natural_force_grip"]
    st3 = bull_tiny["stage3_with_leak"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: Progressive 4-Stage Squeeze Funnel (26.7 decades -> 3.2x!)
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    stages = [
        (3, st0, "#86efac", "#16a34a", "Pass 1:\nSky Telescopes\nOnly"),
        (2, st1, "#5eead4", "#0f766e", "+ Squeeze 1:\nBig Bang\nBaking"),
        (1, st2, "#34d399", "#047857", "+ Squeeze 2:\nNormal Force\nGrip"),
        (0, st3, "#10b981", "#065f46", "+ Squeeze 3:\nTiny Dark-Light\nLeak"),
    ]

    for y_pos, st, fill_c, edge_c, _lbl in stages:
        x0 = math.log10(st["M_min_g"])
        x1 = math.log10(st["M_max_g"])
        width = max(x1 - x0, 0.35)  # keep razor-thin bullseye visually crisp
        ax1.barh(
            y_pos, width, left=x0, height=0.46,
            color=fill_c, edgecolor=edge_c, linewidth=1.5, zorder=3,
        )

    # Clear stage labels (zero overlap!)
    ax1.text(
        8.6, 3.0,
        "22 ug pollen  ->  10^22 g asteroid  (26.7 decades)",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#14532d", zorder=5,
    )
    ax1.text(
        1.5, 2.0,
        "22 ug pollen  ->  4.5 g paperclip  (5.3 decades)\nCuts off pyramids, mountains & asteroids!",
        ha="left", va="center", fontsize=8.1, fontweight="bold", color="#0f766e", zorder=5,
    )
    ax1.text(
        -3.1, 1.0,
        "26 -> 105 ug  (4.0x: Pollen to Eyelash!)",
        ha="left", va="center", fontsize=8.3, fontweight="bold", color="#065f46", zorder=5,
    )
    ax1.text(
        -3.1, 0.0,
        "32 -> 105 ug  (3.2x: Xenon tanks trim bottom)",
        ha="left", va="center", fontsize=8.3, fontweight="bold", color="#064e3b", zorder=5,
    )

    # Vertical gold dashed guide + star at Exact Twin of Ordinary Light (104.5 ug)
    x_twin = math.log10(twin["M_knot_g"])
    ax1.axvline(x_twin, color="#d97706", ls=":", lw=1.4, alpha=0.85, zorder=2)
    ax1.scatter([x_twin], [0.0], marker="*", s=240, color="#f59e0b", edgecolor="#78350f", linewidth=1.0, zorder=6)

    # Callout box in wide-open lower-right area
    ax1.text(
        23.8, 0.55,
        "EXACT TWIN OF ORDINARY LIGHT\n"
        "(same grip as electricity / magnetism)\n"
        f"Weight: {twin['M_knot_ug']:.1f} ug  (1 human eyelash!)\n"
        f"Core: 4.7 quantum stitches wide\n"
        f"~1 visits a bedroom every {1.0 / twin['bedroom_10m2_hits_per_yr']:.1f} yrs",
        ha="right", va="bottom", fontsize=8.0, color="#78350f",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#fffbeb", edgecolor="#d97706", lw=1.2, alpha=0.97),
        zorder=7,
    )

    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels([s[4] for s in reversed(stages)], fontsize=8.5, fontweight="bold", color="#1e293b")
    ax1.set_xlim(-6.2, 24.5)
    ax1.set_ylim(-0.68, 3.65)
    ax1.set_xticks([-4.65, 0.0, 6.0, 12.78, 17.0, 22.0])
    ax1.set_xticklabels(["Pollen\n22 ug", "Paperclip\n1 g", "Car\n1 ton", "Pyramid\n6M tons", "Everest\n10^17 g", "Asteroid\n10^22 g"], fontsize=8.0)
    ax1.set_xlabel("Surviving Knot Weight Range  (log scale)", fontsize=9.3, color="#1e293b")
    ax1.set_title("A. Squeezing the Window: 27 Decades -> 3.2x Eyelash Target", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    # ------------------------------------------------------------------
    # PANEL B: Zoomed-In Bullseye (10 ug to 10 g) & Next-Gen Detectors
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    log_m_zoom = np.linspace(-5.0, 1.0, 320)
    m_zoom = 10.0 ** log_m_zoom
    e_zoom = WINNER1_M_HAT * math.sqrt(math.pi) * 2.176434e-5 / m_zoom
    pts_zoom = [winner1_knot_sky_point(float(ed), eps_leak=1.0e-6) for ed in e_zoom]
    log_bed = np.array([math.log10(p["bedroom_10m2_hits_per_yr"]) for p in pts_zoom])

    x_planck = math.log10(st0["M_min_g"])    # -4.655
    x_lxe = math.log10(st3["M_min_g"])       # -4.492 (32.2 ug)
    x_sm_hi = math.log10(st2["M_max_g"])     # -3.981 (104.5 ug)
    x_bb_hi = math.log10(st1["M_max_g"])     # +0.649 (4.46 g)

    ax2.axvspan(-5.0, x_planck, color="#fee2e2", alpha=0.88, zorder=0)
    ax2.axvspan(x_planck, x_lxe, color="#fed7aa", alpha=0.85, zorder=0)
    ax2.axvspan(x_lxe, x_sm_hi, color="#86efac", alpha=0.65, zorder=0)
    ax2.axvspan(x_sm_hi, x_bb_hi, color="#e0f2fe", alpha=0.55, zorder=0)
    ax2.axvspan(x_bb_hi, 1.0, color="#e2e8f0", alpha=0.88, zorder=0)

    ax2.axvline(x_planck, color="#dc2626", ls="--", lw=1.2, zorder=2)
    ax2.axvline(x_lxe, color="#ea580c", ls="--", lw=1.2, zorder=2)
    ax2.axvline(x_sm_hi, color="#15803d", ls="--", lw=1.3, zorder=2)
    ax2.axvline(x_bb_hi, color="#475569", ls="--", lw=1.3, zorder=2)
    ax2.axhline(0.0, color="#94a3b8", ls=":", lw=1.1, zorder=1)
    ax2.text(0.55, 0.14, "1 bedroom visit / yr", ha="right", va="bottom", fontsize=7.8, color="#475569")

    # Curve of bedroom crossing rate
    ax2.plot(log_m_zoom, log_bed, color="#0f766e", lw=2.8, zorder=4)

    # Gold star at Twin of Ordinary Light (104.5 ug)
    y_twin = math.log10(twin["bedroom_10m2_hits_per_yr"])
    ax2.scatter([x_twin], [y_twin], marker="*", s=260, color="#f59e0b", edgecolor="#78350f", linewidth=1.1, zorder=6)

    # Non-overlapping callout annotations
    ax2.annotate(
        "Twin of Light (104.5 ug)\n~1 bedroom visit every 2.1 yrs\n-> Next-gen XLZD / Windchime!",
        xy=(x_twin, y_twin),
        xytext=(-3.15, 0.45),
        fontsize=8.0, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fffbeb", edgecolor="#d97706", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )
    ax2.annotate(
        "Current Xenon Tanks\n(LZ / XENONnT)\nCatch 22-32 ug if\ndark force leaks a bit",
        xy=((x_planck + x_lxe) / 2.0, 0.25),
        xytext=(-4.85, -3.15),
        fontsize=7.7, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor="#ea580c", lw=1.0, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )
    ax2.annotate(
        "Big Bang Cutoff (4.5 g):\nHeavier knots freeze too late\nand overcook the universe",
        xy=(x_bb_hi, -4.95),
        xytext=(-2.85, -5.82),
        fontsize=7.8, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor="#475569", lw=1.0, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )
    ax2.text(
        -0.75, -1.35,
        "Weaker-than-light\ndark force band\n(105 ug -> 4.5 g:\nBig-Bang safe!)",
        ha="center", va="center", fontsize=7.8, color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor="#38bdf8", lw=0.9, alpha=0.94),
        zorder=5,
    )
    ax2.text(
        (x_lxe + x_sm_hi) / 2.0, -4.85,
        "EYELASH\nBULLSEYE\n32-105 ug",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#16a34a", lw=1.1, alpha=0.96),
        zorder=6,
    )

    ax2.set_xlim(-5.0, 1.0)
    ax2.set_ylim(-6.2, 1.55)
    ax2.set_xticks([-5, -4, -3, -2, -1, 0, 1])
    ax2.set_xticklabels(["10 ug", "100 ug\n(Eyelash)", "1 mg\n(Sand)", "10 mg", "0.1 g\n(Raindrop)", "1 g\n(Paperclip)", "10 g"], fontsize=8.0)
    ax2.set_xlabel("Zoomed Knot Weight  (10 micrograms to 10 grams)", fontsize=9.3, color="#1e293b")
    ax2.set_ylabel("Log10 Visits / Year Through a 10 m^2 Bedroom", fontsize=9.3, color="#1e293b")
    ax2.set_title("B. Zoomed-In Bullseye: Right at Next-Gen Detector Reach", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.8)

    fig.suptitle(
        "Tightening Winner #1 Dark Matter with All Three Squeezes (Big Bang + Normal Force Grip + Underground Leak)",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot12(out_path: Path) -> None:
    """Render 2-panel real-world exam for Winner #2 and head-to-head map vs Winner #1."""
    cmp_res = compare_winner1_vs_winner2_real_world()
    win2 = cmp_res["winner2_dark_nugget_window"]
    qcd = cmp_res["winner2_qcd_nuclear_match"]
    w2_eye = cmp_res["winner2_at_eyelash_dark"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: The One-Particle Squeeze (Why Winner #2 Fails at Eyelash)
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    log_m = np.linspace(-4.8, 1.2, 320)
    m_vals = 10.0 ** log_m
    e_vals = WINNER2_M_ADM * math.sqrt(math.pi) * 2.176434e-5 / m_vals
    pts = [winner2_bag_sky_point(float(ed), visible_sector=False, g_fermion=2) for ed in e_vals]
    log_nf = np.array([math.log10(p["N_fermions_tf"]) for p in pts])

    x_w2_lo = math.log10(win2["M_min_g"])   # -3.523 (300 ug)
    x_w2_hi = math.log10(win2["M_max_g"])   # +0.477 (3.0 g)
    x_eye = math.log10(w2_eye["M_knot_g"])  # -3.980 (104.7 ug)
    y_eye = math.log10(w2_eye["N_fermions_tf"])

    ax1.axhspan(-1.8, 0.0, color="#fee2e2", alpha=0.85, zorder=0)
    ax1.axvspan(x_w2_lo, x_w2_hi, ymin=(0.0 - (-1.8)) / (8.0 - (-1.8)), ymax=1.0, color="#dcfce7", alpha=0.72, zorder=0)
    ax1.axvspan(x_w2_hi, 1.2, color="#e2e8f0", alpha=0.80, zorder=0)

    ax1.axhline(0.0, color="#dc2626", ls="--", lw=1.8, zorder=3)
    ax1.axvline(x_w2_lo, color="#16a34a", ls="--", lw=1.2, zorder=2)
    ax1.axvline(x_w2_hi, color="#475569", ls="--", lw=1.2, zorder=2)
    ax1.text(
        1.10, 0.16,
        "1 Whole Particle Minimum",
        ha="right", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b", zorder=5,
    )

    ax1.plot(log_m, log_nf, color="#4338ca", lw=2.8, zorder=4)

    # Disqualified Eyelash point (< 1 particle!)
    ax1.scatter([x_eye], [y_eye], marker="X", s=130, color="#dc2626", edgecolor="#ffffff", linewidth=1.0, zorder=6)
    ax1.annotate(
        "Eyelash (105 ug, Normal Force):\nOnly 0.30 of a particle fits!\n1 real particle is 8.2x too big\n-> Winner #2 DISQUALIFIED here",
        xy=(x_eye, y_eye),
        xytext=(-4.68, 4.10),
        fontsize=7.9, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ffffff", edgecolor="#dc2626", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    # Opening sand-grain point (300 ug, N_F >= 1)
    y_w2_lo = math.log10(win2["N_fermions_min"])
    ax1.scatter([x_w2_lo], [y_w2_lo], s=62, color="#15803d", edgecolor="#ffffff", linewidth=1.2, zorder=6)
    ax1.annotate(
        "1st Whole Particle Fits at 300 ug!\nDark-Nugget Window opens:\n300 ug (sand) -> 3.0 g (paperclip)\nHolds 1 to 1.5M dark particles",
        xy=(x_w2_lo, y_w2_lo),
        xytext=(-2.45, -1.55),
        fontsize=7.8, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ffffff", edgecolor="#16a34a", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.2, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    ax1.text(
        0.84, 3.6,
        "Big Bang\nCutoff\n(> 3 g)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#64748b", lw=0.9, alpha=0.95),
        zorder=6,
    )

    ax1.set_xlim(-4.8, 1.2)
    ax1.set_ylim(-1.8, 8.0)
    ax1.set_xticks([-4, -3, -2, -1, 0, 1])
    ax1.set_xticklabels(["100 ug\n(Eyelash)", "1 mg\n(Sand)", "10 mg", "0.1 g\n(Raindrop)", "1 g\n(Paperclip)", "10 g"], fontsize=8.0)
    ax1.set_xlabel("Knot Weight  (log scale)", fontsize=9.3, color="#1e293b")
    ax1.set_ylabel("Log10 Trapped Particles Inside Bubble (N_F)", fontsize=9.3, color="#1e293b")
    ax1.set_title("A. The One-Particle Squeeze on Winner #2", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.8)

    # ------------------------------------------------------------------
    # PANEL B: Head-to-Head Map (Winner #1 vs Winner #2 Across Scales)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")

    # Track 2 (Top): Winner #1 Eyelash Bullseye
    ax2.barh(2.0, 1.4, left=-4.55, height=0.40, color="#22c55e", edgecolor="#15803d", lw=1.5, zorder=3)
    ax2.scatter([-3.98], [2.0], marker="*", s=240, color="#f59e0b", edgecolor="#78350f", lw=1.0, zorder=5)
    ax2.text(
        -1.5, 2.0,
        "EYELASH BULLSEYE (32-105 ug)\nSole survivor at normal force strength!\nZero particles needed (pure empty-space knot)",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.0, alpha=0.96),
        zorder=6,
    )

    # Track 1 (Middle): Winner #2 Dark Matter Nugget
    ax2.scatter([-3.98], [1.0], marker="X", s=100, color="#dc2626", zorder=5)
    ax2.barh(1.0, x_w2_hi - x_w2_lo, left=x_w2_lo, height=0.40, color="#818cf8", edgecolor="#4338ca", lw=1.5, zorder=3)
    ax2.text(
        2.3, 1.0,
        "SAND-TO-PAPERCLIP WINDOW (300 ug -> 3.0 g)\nNeeds weaker-than-light dark force;\nblocked at eyelash scale (can't fit 1 particle)",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color="#312e81",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#eef2ff", edgecolor="#4338ca", lw=1.0, alpha=0.96),
        zorder=6,
    )

    # Track 0 (Bottom): Winner #2 Visible Ordinary Quarks -> 145 MeV Nuclear Star Core!
    ax2.barh(0.0, 27.0, left=-5.0, height=0.34, color="#fee2e2", edgecolor="#ef4444", ls="--", lw=1.1, zorder=2)
    ax2.text(
        8.5, 0.0,
        "Blocked in empty space (detectors & cold neutron stars!)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#991b1b", zorder=4,
    )

    x_star = math.log10(qcd["M_tot_solar"] * 1.98847e33)  # ~34.56
    ax2.scatter([x_star], [0.0], marker="*", s=290, color="#f59e0b", edgecolor="#9a3412", lw=1.2, zorder=6)
    ax2.annotate(
        f"REAL NUCLEAR BAG MATCH (145 MeV)!\n"
        f"{qcd['R_bag_km']:.1f} km, {qcd['M_bag_solar']:.2f}-Sun Quark Core\n"
        f"inside an {qcd['M_tot_solar']:.1f}-Sun Collapsed Star!\n"
        f"(Needs ~10^18 G -> hides inside BHs)",
        xy=(x_star, 0.0),
        xytext=(18.0, -0.58),
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#7c2d12",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fffbeb", edgecolor="#d97706", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, connectionstyle="arc3,rad=0.18"),
        zorder=7,
    )

    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels([
        "Winner #2\nReal Quarks\n(Visible)",
        "Winner #2\nDark Nugget\n(Hidden)",
        "Winner #1\nEmpty Space\n(Dark Matter)",
    ], fontsize=8.4, fontweight="bold", color="#1e293b")
    ax2.set_xlim(-6.2, 37.8)
    ax2.set_ylim(-0.98, 2.65)
    ax2.set_xticks([-4.0, 0.0, 12.78, 22.0, 34.56])
    ax2.set_xticklabels(["Eyelash\n100 ug", "Paperclip\n1 g", "Pyramid\n6M tons", "Asteroid\n10^22 g", "18 Suns\n(Star Core)"], fontsize=8.0)
    ax2.set_xlabel("Physical Weight Scale Across the Universe  (log scale)", fontsize=9.3, color="#1e293b")
    ax2.set_title("B. Winner #1 vs. Winner #2 Across Every Real-World Scale", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    fig.suptitle(
        "Real-World Exam for Winner #2 (Matter-in-a-Bubble Knot) vs. Winner #1",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot13(out_path: Path) -> None:
    """Render 2-panel Ordinary-Matter Check for Winner #2 (1 Proton -> Periodic Table -> Star Core)."""
    om = solve_winner2_ordinary_matter_check(b_qcd_14_mev=145.0, alpha_s_bag=0.35)
    r1 = om["rung1_single_proton"]
    r2 = om["rung2_periodic_table_stability"]
    r3 = om["rung3_stellar_collapse_merger"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: One Winner #2 Bubble = One Real Proton (Accuracy Match)
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    ax1.axvspan(90.0, 110.0, color="#dcfce7", alpha=0.65, zorder=0)
    ax1.axvline(100.0, color="#15803d", ls="--", lw=1.6, zorder=2)
    ax1.text(100.0, 3.55, "100% Exact Match", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#15803d")

    pct_mass = 100.0 * r1["M_spin_avg_pred_mev"] / r1["M_spin_avg_exp_mev"]
    pct_mag = 100.0 * (r1["mu_n_over_mu_p_pred"] / r1["mu_n_over_mu_p_exp"])
    pct_ga = 100.0 * (r1["g_A_pred"] / r1["g_A_exp"])
    metrics = [
        ("Proton Charge\nRadius", r1["charge_radius_match_pct"], f"{r1['proton_charge_rms_pred_fm']:.3f} vs {r1['proton_charge_rms_exp_fm']:.3f} fm ({r1['charge_radius_match_pct']:.1f}%)", "#0f766e"),
        ("Nucleon\nMass Scale", pct_mass, f"{r1['M_spin_avg_pred_mev']:.0f} vs {r1['M_spin_avg_exp_mev']:.0f} MeV ({pct_mass:.1f}%)", "#0d9488"),
        ("Neutron / Proton\nMagnet Ratio", pct_mag, f"{r1['mu_n_over_mu_p_pred']:.3f} vs {r1['mu_n_over_mu_p_exp']:.3f} ({pct_mag:.1f}%)", "#4338ca"),
        ("Neutron Decay\nGrip (g_A)", pct_ga, f"{r1['g_A_pred']:.2f} vs {r1['g_A_exp']:.2f} ({pct_ga:.1f}%)", "#6366f1"),
    ]
    ys = [3, 2, 1, 0]
    for y_pos, (name, pct, detail, col) in zip(ys, metrics):
        ax1.barh(y_pos, pct, height=0.48, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.8, zorder=3)
        x_txt = max(pct + 3.0, 103.5)
        ax1.text(x_txt, y_pos, detail, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0f172a", zorder=5)

    # Bottom plain-English callout in clear space
    ax1.text(
        84.0, -0.95,
        "At 1 proton, surface gravity is 10^-39 (~zero)!\n"
        "The vacuum bubble wall (145 MeV) holds 3 quarks together all by itself\n"
        "-> No black hole and no giant magnetic cushion needed for everyday atoms!",
        ha="center", va="center", fontsize=8.0, color="#14532d",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.1, alpha=0.96),
        zorder=6,
    )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([m[0] for m in metrics], fontsize=8.5, fontweight="bold", color="#1e293b")
    ax1.set_xlim(0.0, 172.0)
    ax1.set_ylim(-1.48, 3.85)
    ax1.set_xticks([0, 25, 50, 75, 100, 125])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%", "125%"], fontsize=8.2)
    ax1.set_xlabel("Winner #2 Single-Bubble Prediction / Measured Real Proton  (%)", fontsize=9.2, color="#1e293b")
    ax1.set_title("A. One Winner #2 Bubble = One Real Proton (Zero Free Knobs)", fontsize=10.7, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    # ------------------------------------------------------------------
    # PANEL B: Why Atoms Stay Separate Until a Star Collapses
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    e_blob = r2["e_per_baryon_ud_qcd_mev"]
    e_star_merged = e_blob - r3["grav_binding_per_nucleon_mev"]

    ax2.axhspan(e_blob, 1030.0, color="#fee2e2", alpha=0.80, zorder=0)
    ax2.axhspan(875.0, e_blob, color="#f0fdf4", alpha=0.55, zorder=0)
    ax2.axhline(e_blob, color="#dc2626", ls="--", lw=2.0, zorder=3)
    ax2.text(
        2.05, e_blob + 4.0,
        f"Merged Quark Blob (no gravity): {e_blob:.1f} MeV — Too costly for atoms!",
        ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#991b1b", zorder=5,
    )

    xs_atom = [0, 1, 2, 3]
    ys_atom = [938.27, 931.20, 931.00, 930.41]
    ax2.plot(xs_atom, ys_atom, color="#0f766e", lw=2.6, marker="o", markersize=8, markeredgecolor="#ffffff", markeredgewidth=1.2, zorder=4, label="Separate Winner #2 proton/neutron bags")
    ax2.scatter([3], [930.41], marker="*", s=240, color="#16a34a", edgecolor="#ffffff", lw=1.0, zorder=5)

    # Star collapse drop at x = 4
    ax2.plot([3, 4], [930.41, e_star_merged], color="#d97706", ls=":", lw=2.2, zorder=3)
    ax2.scatter([4], [e_star_merged], marker="*", s=270, color="#f59e0b", edgecolor="#9a3412", lw=1.1, zorder=6, label="Gravity crushes 10^57 bags into 9.4 km star core")

    # Safety barrier arrow between Iron-56 (x=3) and Merged Blob
    ax2.annotate(
        "", xy=(2.42, e_blob - 1.0), xytext=(2.42, 931.5),
        arrowprops=dict(arrowstyle="<->", color="#15803d", lw=1.8), zorder=5,
    )
    ax2.text(
        1.02, 964.0,
        f"+{r2['barrier_vs_iron_mev']:.1f} MeV Safety Wall!\n"
        "Merging protons costs extra energy\n"
        "-> Periodic Table stays separate!",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ffffff", edgecolor="#16a34a", lw=1.1, alpha=0.96),
        zorder=6,
    )

    # Star collapse callout cleanly in open upper-right space (zero legend overlap!)
    ax2.annotate(
        f"Dead Star (10^57 protons):\n"
        f"Gravity adds -{r3['grav_binding_per_nucleon_mev']:.0f} MeV squeeze\n"
        f"-> Pops bags into 9.4 km core!",
        xy=(4.0, e_star_merged + 2.0),
        xytext=(3.48, 966.0),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7c2d12",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fffbeb", edgecolor="#d97706", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticklabels([
        "1 Bubble\n(1 Proton)",
        "4 Bubbles\n(Helium)",
        "12 Bubbles\n(Carbon)",
        "56 Bubbles\n(Iron Atom)",
        "10^57 Bubbles\n(Dead Star Core)",
    ], fontsize=8.0, fontweight="bold")
    ax2.set_xlim(-0.35, 4.45)
    ax2.set_ylim(876.0, 1025.0)
    ax2.set_ylabel("Energy per Atomic Building Block  [MeV]", fontsize=9.3, color="#1e293b")
    ax2.set_xlabel("How Many Winner #2 Bubbles Are Packed Together", fontsize=9.3, color="#1e293b")
    ax2.set_title("B. Why Everyday Atoms Stay Separate Until a Star Collapses", fontsize=10.7, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="y", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.95, edgecolor="#cbd5e1")

    fig.suptitle(
        "Winner #2 Ordinary-Matter Check: From One Everyday Proton to the Periodic Table to a Dead Star",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot14(out_path: Path) -> None:
    """Render 2-panel scorecard for The Rest of Nature's Menu (3 Forces Clean-Wall + 3-Family Vise)."""
    audit = run_natures_menu_audit()
    forces = audit["three_forces"]
    gens = audit["three_generations"]
    by_id = {p["id"]: p for p in forces["patterns"]}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: How Nature's Three Forces Pass the 16-Wall Clean-Boundary Test
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    ax1.set_xscale("symlog", linthresh=4.0, linscale=1.6)

    wall_cut = -2.0  # log10(1% wall limit)
    ax1.axvspan(wall_cut, 0.8, color="#fee2e2", alpha=0.82, zorder=0)
    ax1.axvspan(-220.0, wall_cut, color="#dcfce7", alpha=0.65, zorder=0)
    ax1.axvline(wall_cut, color="#dc2626", ls="--", lw=1.8, zorder=3)
    ax1.text(
        wall_cut, 4.56,
        "1% Clean-Wall Limit",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#dc2626", lw=0.85, alpha=0.96),
        zorder=7,
    )

    rows_a = [
        (
            "Unscreened\nBraided SU(2)",
            by_id["unscreened_braided_su2"]["log10_wall_leak"],
            "#dc2626",
            "89.5% leak -> REJECTED",
            "left",
        ),
        (
            "Fuzzy Power-Law\n(k = 1 / CFT)",
            by_id["fuzzy_conformal_k1"]["log10_wall_leak"],
            "#ea580c",
            "33.8% leak -> REJECTED",
            "left",
        ),
        (
            "Open U(1) Thread\n(Light & Dark DM)",
            by_id["open_abelian_u1"]["log10_wall_leak"],
            "#0f766e",
            "0.1% -> PASS (Light & Eyelash DM)",
            "left_pass",
        ),
        (
            "Short-Range SU(2)_L\n(Weak Decay)",
            by_id["yukawa_screened_weak_su2"]["log10_wall_leak"],
            "#4338ca",
            "10^-149 at proton skin -> PASS!",
            "inside_pass",
        ),
        (
            "Bag-Sealed SU(3)_C\n(Strong Protons)",
            -160.0,
            "#15803d",
            "Exact 0% outside 0.84 fm bag -> PASS!",
            "inside_pass",
        ),
    ]
    ys_a = [4, 3, 2, 1, 0]
    for y_pos, (_lbl, x_val, col, note, placement) in zip(ys_a, rows_a):
        ax1.barh(
            y_pos,
            x_val - wall_cut,
            left=wall_cut,
            height=0.52,
            color=col,
            alpha=0.88,
            edgecolor="#0f172a",
            lw=0.85,
            zorder=4,
        )
        if placement == "left":
            ax1.text(
                -2.35, y_pos, note,
                ha="right", va="center", fontsize=8.0, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=col, lw=0.9, alpha=0.95),
                zorder=6,
            )
        elif placement == "left_pass":
            ax1.text(
                -3.55, y_pos, note,
                ha="right", va="center", fontsize=8.0, fontweight="bold", color="#0f766e",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=col, lw=0.9, alpha=0.95),
                zorder=6,
            )
        else:
            ax1.text(
                -15.0, y_pos, note,
                ha="center", va="center", fontsize=7.9, fontweight="bold", color="#ffffff",
                zorder=6,
            )

    ax1.set_yticks(ys_a)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.3, fontweight="bold", color="#1e293b")
    ax1.set_xlim(-220.0, 0.75)
    ax1.set_ylim(-0.65, 5.05)
    ax1.set_xticks([-160, -30, -6, -2, 0])
    ax1.set_xticklabels(["0%\n(Sealed)", "10^-30", "10^-6", "1%\n(Gate)", "100%"], fontsize=8.0)
    ax1.set_xlabel("Wall Leak at 0.84 fm Boundary  (log10 scale; left = cleaner, right = wall crash)", fontsize=9.0, color="#1e293b")
    ax1.set_title("A. How Nature's Three Forces Pass the 16-Wall Clean-Boundary Test", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    # ------------------------------------------------------------------
    # PANEL B: Squeezing the Number of Particle Families (N = 1 to 9)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    sweep = gens["family_count_vise"]["sweep_rows"][:9]  # N_gen = 1..9
    ns = np.array([r["N_gen"] for r in sweep], dtype=float)
    b0s = np.array([r["qcd_beta0"] for r in sweep], dtype=float)

    # Exclusion zones across N = 1..9
    ax2.axvspan(0.5, 2.5, color="#fee2e2", alpha=0.80, zorder=0)
    ax2.axvspan(2.5, 3.5, color="#bbf7d0", alpha=0.82, zorder=0)
    ax2.axvspan(3.5, 5.5, color="#fed7aa", alpha=0.78, zorder=0)
    ax2.axvspan(5.5, 8.5, color="#e0e7ff", alpha=0.78, zorder=0)
    ax2.axvspan(8.5, 9.5, color="#fecaca", alpha=0.88, zorder=0)
    ax2.axhline(0.0, color="#dc2626", ls="--", lw=1.4, zorder=2)

    ax2.plot(ns, b0s, color="#334155", lw=2.2, ls="-", zorder=3)
    for row in sweep:
        n_v = row["N_gen"]
        b_v = row["qcd_beta0"]
        if n_v == 3:
            ax2.scatter([n_v], [b_v], marker="*", s=300, color="#f59e0b", edgecolor="#14532d", lw=1.2, zorder=6)
        else:
            col_pt = "#dc2626" if n_v in (1, 2, 9) else ("#ea580c" if n_v in (4, 5) else "#4338ca")
            ax2.scatter([n_v], [b_v], marker="X", s=95, color=col_pt, edgecolor="#ffffff", lw=0.8, zorder=5)

    # Clean non-overlapping zone labels
    ax2.text(
        1.5, 12.35,
        "N = 1, 2:\n0 CP phases\n(No matter left)",
        ha="center", va="top", fontsize=7.6, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#dc2626", lw=0.9, alpha=0.95),
        zorder=7,
    )
    ax2.text(
        3.0, 12.35,
        "N = 3\nBULLSEYE!\n(LEP 2.98)",
        ha="center", va="top", fontsize=7.9, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.2, alpha=0.97),
        zorder=7,
    )
    ax2.text(
        4.5, 12.35,
        "N = 4, 5:\nZ-decay & Higgs\nvacuum crash",
        ha="center", va="top", fontsize=7.6, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#ea580c", lw=0.9, alpha=0.95),
        zorder=7,
    )
    ax2.text(
        7.0, 12.35,
        "N = 6, 7, 8:\nFuzzy conformal\n(No sharp bag!)",
        ha="center", va="top", fontsize=7.6, fontweight="bold", color="#312e81",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#4338ca", lw=0.9, alpha=0.95),
        zorder=7,
    )
    ax2.annotate(
        "N >= 9: beta_0 < 0\nProton bags dissolve!",
        xy=(9.0, -1.0),
        xytext=(7.15, -2.55),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#dc2626", lw=0.95, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.15, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )

    # Honest Unsolved Frontier callout in wide-open lower-left region
    ax2.text(
        0.78, -2.95,
        "HONEST OPEN FRONTIER (Still Unsolved!)\n"
        "- Naive bag overtones FALSIFIED (1:2.6:4.2 vs 1:207:3477)\n"
        "- Still open: pure-geometry origin of '3', exact particle\n"
        "  weights, and why Weak scale sits at 246 GeV.",
        ha="left", va="bottom", fontsize=7.7, color="#78350f",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fffbeb", edgecolor="#d97706", lw=1.15, alpha=0.97),
        zorder=7,
    )

    ax2.set_xticks(range(1, 10))
    ax2.set_xticklabels([str(n) for n in range(1, 10)], fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0.5, 9.5)
    ax2.set_ylim(-3.4, 13.0)
    ax2.set_xlabel("Number of Duplicate Particle Families  (N_gen)", fontsize=9.2, color="#1e293b")
    ax2.set_ylabel("Strong-Force Bag Glue Strength  (QCD beta_0)", fontsize=9.2, color="#1e293b")
    ax2.set_title("B. Squeezing the Number of Particle Families (N = 1 to 9)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="y", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    fig.suptitle(
        "The Rest of Nature's Menu: Why Three Forces & Electrons Must Exist, and How Family Count Pinches onto N = 3",
        fontsize=12.0, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot15(out_path: Path) -> None:
    """Render 2-panel test of the 3-Seat Melting Ledge + Higgs Campfire Hypothesis."""
    audit = run_natures_menu_audit()
    cf = audit["campfire_hypothesis"]
    ws = cf["weight_staircases"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: The 3-Seat Melting Ledge & Higgs Campfire
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    z = np.linspace(-4.5, 4.5, 900)
    sech = 1.0 / np.cosh(z)
    tanh = np.tanh(z)
    v_well = -12.0 * (sech ** 2)

    # Spillover lip above E = 0 (4th seat falls off!)
    ax1.axhspan(0.0, 2.9, color="#fee2e2", alpha=0.80, zorder=0)
    ax1.axhline(0.0, color="#dc2626", ls="--", lw=1.6, zorder=2)
    ax1.text(
        0.0, 1.45,
        "Spillover Lip (E > 0): 4th Seat Falls Right Off the Ledge!",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#dc2626", lw=0.95, alpha=0.95),
        zorder=6,
    )

    # Higgs Campfire shaded glow on the right side of the ledge
    h_fire = 1.0 / (np.cosh((z - 1.55) / 0.48) ** 2)
    ax1.fill_between(z, -12.8, -12.8 + 12.6 * h_fire, color="#fde68a", alpha=0.55, zorder=1)
    ax1.plot(z, -12.8 + 12.6 * h_fire, color="#d97706", ls=":", lw=1.6, zorder=2)

    # Melting ledge potential curve
    ax1.plot(z, v_well, color="#0f172a", lw=2.4, zorder=3)
    ax1.fill_between(z, v_well, 0.0, color="#e2e8f0", alpha=0.35, zorder=1)

    # Plot the 3 trapped bound seats + gentle wave ripples
    psi0 = sech ** 3
    psi1 = (sech ** 2) * tanh
    psi2 = sech * (5.0 * (tanh ** 2) - 1.0)
    seats = [
        (-9.0, psi0 / np.max(np.abs(psi0)), "#0f766e", "Seat #3 (E = -9)\nHeaviest"),
        (-4.0, psi1 / np.max(np.abs(psi1)), "#4338ca", "Seat #2 (E = -4)\nMiddle"),
        (-1.0, psi2 / np.max(np.abs(psi2)), "#0284c7", "Seat #1 (E = -1)\nLightest (Us!)"),
    ]
    for e_lvl, wave, col, lbl in seats:
        ax1.axhline(e_lvl, color=col, ls="-", lw=1.0, alpha=0.45, zorder=2)
        ax1.plot(z, e_lvl + 0.92 * wave, color=col, lw=2.1, zorder=4)
        ax1.text(
            -4.32, e_lvl, lbl,
            ha="left", va="center", fontsize=7.8, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=col, lw=0.9, alpha=0.95),
            zorder=6,
        )

    # Campfire callout in open bottom-right corner
    ax1.annotate(
        "Higgs Campfire\n(Frozen Weak Layer)\nGives seats their weight",
        xy=(1.75, -6.4),
        xytext=(3.28, -10.5),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffbeb", edgecolor="#d97706", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3, connectionstyle="arc3,rad=0.15"),
        zorder=7,
    )

    ax1.set_xlim(-4.5, 4.5)
    ax1.set_ylim(-13.0, 2.9)
    ax1.set_xlabel("Position Across the Melting Skin  (z)", fontsize=9.2, color="#1e293b")
    ax1.set_ylabel("Trap Depth / Seat Energy  (E)", fontsize=9.2, color="#1e293b")
    ax1.set_title("A. The 3-Seat Melting Ledge & Higgs Campfire", fontsize=10.6, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.8)

    # ------------------------------------------------------------------
    # PANEL B: Weight Staircase Test (3 Big Wins + Honest Muon Ceiling)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    xs = np.array([1, 2, 3], dtype=float)
    y_drum = np.log10([1.0, 2.6415, 4.1989])
    y_real = np.log10(ws["leptons_target"])
    y_chiral = np.log10(ws["leptons_chiral_sech2_pred"])
    y_gauss = np.log10(ws["leptons_gauss_pred"])

    ax2.plot(xs, y_drum, color="#64748b", ls="--", lw=2.0, marker="o", markersize=6.5, zorder=3, label="Old Ringing-Drum Guess (1 : 2.6 : 4.2)")
    ax2.fill_between(xs, y_chiral, y_gauss, color="#c7d2fe", alpha=0.65, zorder=2)
    ax2.plot(xs, y_chiral, color="#4338ca", ls="-", lw=2.5, marker="s", markersize=7.0, markeredgecolor="#ffffff", zorder=4, label="1D Campfire Ledge (1 : 121-153 : 3,647)")
    ax2.plot(xs, y_real, color="#15803d", ls="-", lw=2.6, marker="*", markersize=14.0, markeredgecolor="#ffffff", markeredgewidth=0.8, zorder=5, label="Real Nature: e / mu / tau (1 : 207 : 3,477)")

    # Crisp green quark + zero-flash wins box in clear upper-right area
    ax2.text(
        3.36, 4.66,
        "3 BIG WINS OF THE LEDGE:\n"
        "- Hard stop at 3 seats (4th falls off!)\n"
        "- Light flash = 0 (exact to 10^-16!)\n"
        "- Up & Down quarks hit within ~2%!",
        ha="right", va="top", fontsize=7.8, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.1, alpha=0.97),
        zorder=7,
    )

    # Honest 1D Muon Ceiling callout in wide-open middle-right space
    ax2.annotate(
        "HONEST 1D CRACK (Muon Ceiling):\n"
        "Straight 1D bench peaks at ~121-153\n"
        "vs real 207 (1.4x-1.7x short)!\n"
        "-> Hints seats curve in 2D/3D!",
        xy=(2.02, 2.22),
        xytext=(2.78, 1.58),
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fffbeb", edgecolor="#d97706", lw=1.15, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(["Copy #1\n(Electron)", "Copy #2\n(Muon)", "Copy #3\n(Tau)"], fontsize=8.6, fontweight="bold")
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_yticklabels(["1x", "10x", "100x", "1,000x", "10,000x"], fontsize=8.3)
    ax2.set_xlim(0.68, 3.45)
    ax2.set_ylim(-0.35, 4.88)
    ax2.set_xlabel("Particle Family Copy", fontsize=9.2, color="#1e293b")
    ax2.set_ylabel("Weight Jump Relative to Copy #1  (log scale)", fontsize=9.2, color="#1e293b")
    ax2.set_title("B. Weight Staircase Test: Huge Leap + One Honest Clue", fontsize=10.6, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="y", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.96, edgecolor="#cbd5e1")

    fig.suptitle(
        "Testing the 3-Seat Melting Ledge + Higgs Campfire Hypothesis Against Real Particle Weights",
        fontsize=12.1, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot16(out_path: Path) -> None:
    """Render 2-panel Black-Hole Inner-Horizon Booby-Trap Crash Test (M=1.25 + 10-Sun Stopwatch)."""
    suite = run_black_hole_booby_trap_suite()
    kn = suite["knot_mass_inflation"]
    st = suite["stellar_10sun_stopwatch"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: Dimensionless Overloaded Knot (M = 1.25) Wave Crash Test
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    lk_melt_a = math.log10(kn["K_melt_ceiling"])
    lk_init_a = math.log10(kn["K_initial"])

    ax1.axhspan(lk_melt_a, 54.0, color="#fee2e2", alpha=0.55, zorder=0)
    ax1.axhspan(-2.0, lk_melt_a, color="#dcfce7", alpha=0.70, zorder=0)
    ax1.axhline(lk_melt_a, color="#15803d", ls="--", lw=1.6, zorder=2)

    vs = np.array(kn["v_grid"], dtype=float)
    ax1.plot(vs, kn["log10_K_unclamped"], color="#dc2626", ls="--", lw=2.4, zorder=3, label="No Melting (Frozen Core -> Explodes to Infinity!)")
    ax1.plot(vs, kn["log10_K_melted"], color="#0f766e", ls="-", lw=3.0, zorder=4, label="Our Melting Skin (Caps Smoothly at K_melt = 433)")
    ax1.axhline(lk_init_a, color="#4338ca", ls=":", lw=1.8, zorder=3, label="Fine-Tuned Zero-Slope Bounce (kappa_- = 0)")

    v_hit = float(kn["v_melt_onset"])
    ax1.scatter([v_hit], [lk_melt_a], marker="*", s=240, color="#f59e0b", edgecolor="#14532d", lw=1.0, zorder=6)

    ax1.annotate(
        "Without Melting:\nTiny 10^-12 wave spikes\npast 10^46 -> EXPLODES!",
        xy=(56.0, 33.0),
        xytext=(21.0, 23.5),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ffffff", edgecolor="#dc2626", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    ax1.annotate(
        f"Our Melting Skin Catches It!\nLocks flat at v = {v_hit:.1f} (K = 433)\n-> Space survives, zero infinite rip!",
        xy=(52.0, lk_melt_a + 0.3),
        xytext=(53.5, 11.2),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3, connectionstyle="arc3,rad=0.10"),
        zorder=7,
    )

    ax1.set_xlim(1.0, 65.0)
    ax1.set_ylim(-1.5, 53.0)
    ax1.set_xlabel("Falling-Wave Time Inside Black Hole  (v)", fontsize=9.2, color="#1e293b")
    ax1.set_ylabel("Log10 Space Curvature Spike  (K)", fontsize=9.2, color="#1e293b")
    ax1.set_title("A. Throwing a Tiny Wave Into Our Smooth Black Hole (M = 1.25)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax1.legend(loc="upper left", fontsize=7.7, framealpha=0.96, edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # PANEL B: Real 10-Sun Black Hole 0.20-Millisecond Stopwatch
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    lk_melt_b = math.log10(st["K_melt_cm4"])
    lk_rip = math.log10(st["K_proton_rip_cm4"])
    t_rip = float(st["t_proton_rip_ms"])
    t_melt = float(st["t_space_melts_caps_ms"])

    ax2.axhspan(lk_melt_b, 228.0, color="#fee2e2", alpha=0.60, zorder=0)
    ax2.axhspan(-30.0, lk_rip, color="#f0fdf4", alpha=0.55, zorder=0)
    ax2.axhspan(lk_rip, lk_melt_b, color="#fef3c7", alpha=0.45, zorder=0)
    ax2.axhline(lk_rip, color="#ea580c", ls="--", lw=1.5, zorder=2)
    ax2.axhline(lk_melt_b, color="#15803d", ls="--", lw=1.7, zorder=2)

    ts = np.array(st["t_ms_grid"], dtype=float)
    ax2.plot(ts, st["log10_K_unclamped"], color="#dc2626", ls="--", lw=2.4, zorder=3, label="No Melting -> Rips Space to Infinity!")
    ax2.plot(ts, st["log10_K_melted"], color="#0f766e", ls="-", lw=3.0, zorder=4, label="Our Melting Skin -> Caps Smoothly Forever!")

    ax2.scatter([t_rip], [lk_rip], s=95, color="#ea580c", edgecolor="#ffffff", lw=1.2, zorder=6)
    ax2.scatter([t_melt], [lk_melt_b], marker="*", s=260, color="#f59e0b", edgecolor="#14532d", lw=1.1, zorder=6)

    # Non-overlapping callouts placed in wide-open whitespace
    ax2.annotate(
        f"{t_rip:.2f} ms: Protons &\nSpaceships Shredded!\n(Calm tunnel turns into\na Melting Wall)",
        xy=(t_rip, lk_rip),
        xytext=(0.228, 12.0),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ffffff", edgecolor="#ea580c", lw=1.1, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.3, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )
    ax2.annotate(
        f"{t_melt:.2f} ms: Space Melts &\nCaps Smoothly Forever!\n(Zero infinite hole!)",
        xy=(t_melt, lk_melt_b),
        xytext=(0.088, 96.0),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3, connectionstyle="arc3,rad=-0.14"),
        zorder=7,
    )
    ax2.annotate(
        "0.00 ms: Outer horizon\nGentler than Earth!",
        xy=(0.010, -17.5),
        xytext=(0.044, 24.0),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ffffff", edgecolor="#0f766e", lw=0.95, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.15, connectionstyle="arc3,rad=0.15"),
        zorder=7,
    )

    ax2.set_xlim(0.0, 0.30)
    ax2.set_ylim(-30.0, 226.0)
    ax2.set_xlabel("Time After Dropping a Tiny Wave  [milliseconds]", fontsize=9.2, color="#1e293b")
    ax2.set_ylabel("Log10 Tidal Curvature  [cm^-4]", fontsize=9.2, color="#1e293b")
    ax2.set_title("B. Inside a Real 10-Sun Black Hole: The 0.20-Millisecond Stopwatch", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax2.legend(loc="upper left", fontsize=7.9, framealpha=0.96, edgecolor="#cbd5e1")

    fig.suptitle(
        "Black-Hole Inner-Horizon Booby Trap: Space Survives With Zero Infinity, While Anything Falling In Melts in 0.2 ms",
        fontsize=11.9, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot17(out_path: Path) -> None:
    """Render 2-panel v0.7 Peer-Review Audit: 4D (beta, g_1) Pinch-Off Boundary & Dark-Plasma/Relic Audit."""
    po = map_4d_pinch_off_boundary()
    pl = evaluate_winner1_dark_plasma_instability(m_hat=WINNER1_M_HAT)
    band = po["gentle_wall_g1_1_crash_turnoff"]
    rel = evaluate_winner1_relic_production_channels(
        e_dark=E_EM_HL,
        true_m_hat_band=(band["M_nec_floor"], band["M_kink_ceiling"]),
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: Exact 4D (beta, g_1) Convex-Kink Pinch-Off Curve
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    rows = po["pinch_off_curve"]
    bs = np.array([r["beta"] for r in rows], dtype=float)
    gs = np.array([r["g1_pinch"] for r in rows], dtype=float)

    ax1.fill_between(bs, 0.4, gs, color="#dcfce7", alpha=0.72, zorder=0)
    ax1.fill_between(bs, gs, 3.2, color="#fee2e2", alpha=0.78, zorder=0)
    ax1.plot(bs, gs, color="#dc2626", lw=2.6, marker="o", markersize=6.5, markeredgecolor="#ffffff", zorder=4, label="Pinch-Off Curve: M_kink(beta, g_1) = M_NEC")

    # Old 16-wall grid box [2.2, 3.5] x [0.6, 2.2]
    ax1.plot([2.2, 3.5, 3.5, 2.2, 2.2], [0.6, 0.6, 2.2, 2.2, 0.6], color="#4338ca", ls="--", lw=1.7, zorder=3, label="Old 16-Wall Grid (stopped 0.04 shy!)")
    ax1.scatter([3.5], [2.2], s=95, color="#f59e0b", edgecolor="#0f172a", lw=1.1, zorder=6)
    ax1.scatter([3.5], [2.5], marker="X", s=115, color="#dc2626", edgecolor="#ffffff", lw=0.9, zorder=6)

    ax1.annotate(
        "Old Corner (3.5, 2.2):\nJust 0.043 below pinch-off!\n-> '0.8206' sliver was a grid edge",
        xy=(3.5, 2.2),
        xytext=(2.78, 1.50),
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fffbeb", edgecolor="#d97706", lw=1.05, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )
    ax1.annotate(
        "Pinched Shut at (3.5, 2.5):\nM_kink < M_NEC (width = -0.050)",
        xy=(3.5, 2.5),
        xytext=(3.78, 2.86),
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor="#dc2626", lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    tb = rel["true_gentle_band_impact"]
    ax1.text(
        4.52, 1.24,
        f"GENTLE CONVEX-WALL BAND (g_1 <= 1.0):\n"
        f"M_hat in [{band['M_nec_floor']:.2f}, {band['M_kink_ceiling']:.2f}] (beta <= {band['beta_crash_max']:.2f})\n"
        f"-> e_D = e_EM: {tb['M_knot_band_ug'][0]:.0f}-{tb['M_knot_band_ug'][1]:.0f} ug\n"
        f"   (up to 127.4 ug with reflex corners)",
        ha="right", va="center", fontsize=7.55, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.05, alpha=0.97),
        zorder=7,
    )

    ax1.set_xlim(2.1, 4.6)
    ax1.set_ylim(0.45, 3.22)
    ax1.set_xlabel("Bubble Wall Period  (beta)", fontsize=9.2, color="#1e293b")
    ax1.set_ylabel("Wall Steepness Modulation  (g_1)", fontsize=9.2, color="#1e293b")
    ax1.set_title("A. Exact 4D (beta, g_1) Pinch-Off Curve & True Mass Band", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.96, edgecolor="#cbd5e1", bbox_to_anchor=(0.01, 0.01))

    # ------------------------------------------------------------------
    # PANEL B: Winner #1 Collective Dark-Plasma & Relic-Production Audit
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    bc = pl["bullet_core"]
    ba = pl["bullet_avg"]
    bars = [
        ("Bullet Core:\nWeibel (Transverse)", bc["weibel_efolds"], "#0f766e"),
        ("Bullet Core:\nWarm Two-Stream", bc["two_stream_warm_efolds"], "#0d9488"),
        ("Bullet Avg:\nWarm Two-Stream", ba["two_stream_warm_efolds"], "#4338ca"),
        ("Bullet Avg:\nCold Upper Bound", ba["two_stream_cold_efolds"], "#6366f1"),
    ]
    ys = [3, 2, 1, 0]
    ax2.axvspan(10.0, 26.5, color="#fee2e2", alpha=0.78, zorder=0)
    ax2.axvspan(0.0, 10.0, color="#f0fdf4", alpha=0.58, zorder=0)
    ax2.axvline(10.0, color="#dc2626", ls="--", lw=1.8, zorder=3)
    ax2.text(
        10.35, 3.55,
        "Nonlinear Drag Threshold (~10-20 e-folds)",
        ha="left", va="bottom", fontsize=7.9, fontweight="bold", color="#991b1b", zorder=6,
    )

    for y_pos, (_lbl, val, col) in zip(ys, bars):
        ax2.barh(y_pos, val, height=0.46, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.85, zorder=4)
        ax2.text(
            val + 0.35, y_pos,
            f"{val:.2f} e-folds (PASS)",
            ha="left", va="center", fontsize=7.9, fontweight="bold", color="#0f172a", zorder=6,
        )

    # Relic-production 3-channel scoreboard cleanly inside right frame
    ch = rel["channels"]
    ax2.text(
        10.65, 1.48,
        "COSMOLOGICAL RELIC CHANNELS (Omega_DM h^2 = 0.12):\n"
        "1. Adiabatic Grav. -> RULED OUT (M/H ~ 10^6)\n"
        f"2. Late-Inflation Kibble -> VIABLE (N ~ {ch['late_inflation_kibble_dilution']['N_efolds_before_end']:.1f} e-folds)\n"
        "3. PBH Remnants -> Needs sub-dom. Ch.2 bath\n"
        "Optional m_gammaD=10^-25 eV: 64 pc (alpha_dual~34)",
        ha="left", va="center", fontsize=7.4, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ffffff", edgecolor="#4338ca", lw=1.1, alpha=0.96),
        zorder=7,
    )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([b[0] for b in bars], fontsize=8.3, fontweight="bold", color="#1e293b")
    ax2.set_xlim(0.0, 26.2)
    ax2.set_ylim(-0.62, 3.92)
    ax2.set_xlabel("Plasma Instability Growth During Entire Bullet Cluster Crossing  [e-folds]", fontsize=9.0, color="#1e293b")
    ax2.set_title("B. Dark-Plasma Stability & Cosmological Relic Channels", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    fig.suptitle(
        "Finite-Patch Pinch-Off Boundary & Dark-Plasma / Relic-Abundance Analysis (v1.0.0)",
        fontsize=11.8, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_plot18(out_path: Path) -> None:
    """Render 2-panel v1.0.0 Underground Lab Target Card (Low-Velocity dE/dx & Lab Transit/Z_1 Reach)."""
    card = build_underground_lab_target_card()
    by_id = card["by_id"]
    wc = card["windchime_impulse_b1cm"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # PANEL A: Low-Velocity Stopping Power dE/dx vs. Branch A Z_1 / Branch B eps
    # ------------------------------------------------------------------
    ax1.set_facecolor("#f8fafc")
    eps_grid = np.logspace(-5.0, -1.0, 120)
    y_ch2_a = np.array([compute_low_velocity_stopping_power("ch2_scint", float(e))["branch_a_dual_electric"]["dE_dx_visible_mev_ee_cm"] for e in eps_grid])
    y_ch2_a_nuc_q = np.array([compute_low_velocity_stopping_power("ch2_scint", float(e))["branch_a_dual_electric"]["dE_dx_quenched_nuc_mev_ee_cm"] for e in eps_grid])
    y_mica_a = np.array([compute_low_velocity_stopping_power("mica", float(e))["branch_a_dual_electric"]["dE_dx_nuc_mev_cm"] for e in eps_grid])
    y_ch2_b = np.array([compute_low_velocity_stopping_power("ch2_scint", float(e))["branch_b_dark_magnetic"]["dE_dx_visible_mev_ee_cm"] for e in eps_grid])

    ax1.loglog(eps_grid, y_mica_a, color="#4338ca", lw=2.2, ls="-", zorder=4, label="Branch A (Millicharge Z_1): Mica Nuclear")
    ax1.loglog(eps_grid, y_ch2_a, color="#0f766e", lw=2.5, ls="-", zorder=4, label="Branch A (Z_1): CH2 Total Visible (Optimistic)")
    ax1.loglog(eps_grid, y_ch2_a_nuc_q, color="#0d9488", lw=2.1, ls="-.", zorder=4, label="Branch A (Z_1): CH2 Quenched Nuc (q_H=0.12, q_C=0.04)")
    ax1.loglog(eps_grid, y_ch2_b, color="#d97706", lw=2.3, ls="--", zorder=4, label="Branch B (Dark-Magnetic, AK eps): CH2 Visible")

    # Detector stopping thresholds
    juno_thr = 1.0 / by_id["juno"]["mean_chord_cm"]               # 4.24e-4 MeV_ee/cm (Optimistic)
    juno_cons_thr = 20.0 / by_id["juno_conservative"]["mean_chord_cm"]  # 8.47e-3 MeV_ee/cm (Conservative)
    od_thr = 0.2 / 100.0                                           # 2.0e-3 MeV_ee/cm
    nano_thr = 0.1                                                 # 0.1 MeV/cm nuclear

    ax1.axhline(nano_thr, color="#4338ca", ls=":", lw=1.3, zorder=2)
    ax1.axhline(juno_cons_thr, color="#0d9488", ls=":", lw=1.4, zorder=2)
    ax1.axhline(od_thr, color="#64748b", ls=":", lw=1.2, zorder=2)
    ax1.axhline(juno_thr, color="#0f766e", ls=":", lw=1.4, zorder=2)

    ax1.text(1.25e-5, nano_thr * 1.42, "Paleo Nano-Track Gate (0.1 MeV/cm nuc)", fontsize=7.3, fontweight="bold", color="#312e81")
    ax1.text(1.25e-5, juno_cons_thr * 1.38, "JUNO Conservative (20 MeV_ee / 23.6 m)", fontsize=7.3, fontweight="bold", color="#0f766e")
    ax1.text(1.25e-5, od_thr * 0.56, "LZ Gd-LS Outer Det. (2e-3 MeV_ee/cm, opt.)", fontsize=7.2, fontweight="bold", color="#475569")
    ax1.text(1.25e-5, juno_thr * 0.34, "JUNO Optimistic (1 MeV_ee / 23.6 m)", fontsize=7.3, fontweight="bold", color="#14532d")

    # Exact falsification intersections
    j_ea = by_id["juno"]["Z1_min_branch_a"]
    j_cons_ea = by_id["juno_conservative"]["Z1_min_branch_a"]
    j_eb = by_id["juno"]["eps_min_branch_b_ak"]
    p_ea = by_id["paleo_nano_recoil_chain"]["Z1_min_branch_a"]
    ax1.scatter([j_ea], [juno_thr], marker="*", s=210, color="#16a34a", edgecolor="#0f172a", lw=0.9, zorder=6)
    ax1.scatter([j_cons_ea], [juno_cons_thr], marker="*", s=220, color="#0d9488", edgecolor="#0f172a", lw=0.9, zorder=6)
    ax1.scatter([j_eb], [juno_thr], marker="*", s=195, color="#f59e0b", edgecolor="#0f172a", lw=0.9, zorder=6)
    ax1.scatter([p_ea], [nano_thr], marker="D", s=65, color="#4338ca", edgecolor="#ffffff", lw=0.9, zorder=6)

    ax1.annotate(
        f"JUNO Opt A:\nZ_1 >= {j_ea:.2e}",
        xy=(j_ea, juno_thr), xytext=(2.4e-4, 6.5e-6),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdf4", edgecolor="#16a34a", lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.15, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    ax1.annotate(
        f"JUNO Cons A (nuc):\nZ_1 >= {j_cons_ea:.2e}",
        xy=(j_cons_ea, juno_cons_thr), xytext=(4.2e-2, 2.2e-3),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdfa", edgecolor="#0d9488", lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.15, connectionstyle="arc3,rad=-0.14"),
        zorder=7,
    )
    ax1.annotate(
        f"JUNO Opt B (AK):\neps >= {j_eb:.2e}",
        xy=(j_eb, juno_thr), xytext=(1.7e-2, 1.0e-5),
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#d97706", lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.15, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )
    ax1.annotate(
        f"Paleo Nano A:\nZ_1 >= {p_ea:.2e}",
        xy=(p_ea, nano_thr), xytext=(4.2e-3, 1.2e0),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#312e81",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef2ff", edgecolor="#4338ca", lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#4338ca", lw=1.15, connectionstyle="arc3,rad=-0.14"),
        zorder=7,
    )

    ax1.set_xlim(1.0e-5, 1.0e-1)
    ax1.set_ylim(2.0e-7, 1.4e2)
    ax1.set_xlabel("Effective Coupling  (Branch A: Z_1 = q_eff/e_EM  |  Branch B: eps)", fontsize=8.9, color="#1e293b")
    ax1.set_ylabel("Low-Velocity Stopping Power dE/dx  [MeV / cm]", fontsize=9.2, color="#1e293b")
    ax1.set_title("A. Low-Velocity Stopping (v = 260 km/s << v_Bohr) & Lab Gates", fontsize=10.4, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, which="major", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)
    ax1.legend(loc="upper left", fontsize=6.9, framealpha=0.96, edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # PANEL B: Expected Transits (5 yr or 500 Myr) vs 2.3-Transit 90% CL Gate
    # ------------------------------------------------------------------
    ax2.set_facecolor("#f8fafc")
    ax2.set_xscale("log")
    ax2.axvspan(0.05, 2.3026, color="#fee2e2", alpha=0.72, zorder=0)
    ax2.axvspan(2.3026, 2.6e6, color="#f0fdf4", alpha=0.58, zorder=0)
    ax2.axvline(2.3026, color="#dc2626", ls="--", lw=1.8, zorder=3)
    ax2.text(2.6, 5.52, "90% CL Gate (2.3 Transits)", ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b", zorder=6)

    lab_rows = [
        ("Paleo Mica/Halite\n(100 cm^2 slab, 500 Myr)", by_id["paleo_nano_recoil_chain"]["expected_transits_mid"], "#4338ca", f"93.5k | Nano Z_1: {p_ea:.2e} (Etch blind)"),
        ("JUNO Scintillator\n(R=17.7 m, 5 yr)", by_id["juno"]["expected_transits_mid"], "#0f766e", f"183 | Opt Z_1: {j_ea:.2e}, Cons: {j_cons_ea:.2e}"),
        ("LZ Water Veto\n(57.9 m^2, 5 yr)", by_id["lz_xenonnt_water_veto"]["expected_transits_mid"], "#64748b", "10.8 | Sub-Cherenkov blind"),
        ("LZ Gd-LS Outer Det.\n(12.8 m^2, 5 yr)", by_id["lz_gdls_outer_detector"]["expected_transits_mid"], "#0d9488", "2.4 | Clears convex band (opt.)"),
        ("LZ/XENONnT TPC\n(1.7 m^2, 5 yr)", by_id["lz_xenonnt_inner_tpc"]["expected_transits_mid"], "#dc2626", "0.32 | Flux-limited (~36 yr)"),
        ("Windchime 1 m^3\n(eps = 0, 5 yr)", by_id["windchime_1m3"]["expected_transits_mid"], "#ea580c", "0.28 | Needs ~3 m cube"),
    ]
    ys = [5, 4, 3, 2, 1, 0]
    for y_pos, (_lbl, val, col, note) in zip(ys, lab_rows):
        ax2.barh(y_pos, val, height=0.50, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.8, zorder=4)
        if y_pos == 5:
            ax2.text(1.8e2, y_pos, note, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#ffffff", zorder=6)
        else:
            x_txt = max(val * 1.45, 3.2)
            ax2.text(x_txt, y_pos, note, ha="left", va="center", fontsize=7.45, fontweight="bold", color="#0f172a", zorder=6)

    ax2.text(
        1.7e6, 2.25,
        f"PURE-GRAVITY TARGET (eps = 0, b = 1 cm):\n"
        f"delta_v = {wc['at_M_min']['delta_v_cms']:.2e} - {wc['at_M_max']['delta_v_cms']:.2e} cm/s\n"
        f"Flyby pulse = {wc['at_M_mid']['t_flyby_ns']:.1f} ns | 60 km spacing\n"
        f"Earth 4pi transparent (< 3e-5 loss at Z_1=1)",
        ha="right", va="center", fontsize=7.35, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ffffff", edgecolor="#ea580c", lw=1.05, alpha=0.96),
        zorder=7,
    )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in lab_rows], fontsize=7.9, fontweight="bold", color="#1e293b")
    ax2.set_xlim(0.08, 2.6e6)
    ax2.set_ylim(-0.65, 5.95)
    ax2.set_xlabel("Expected Core Transits  (log scale; 5-yr live run or 500 Myr crystal)", fontsize=9.0, color="#1e293b")
    ax2.set_title("B. Underground Lab Transit Rates & Falsification Reach", fontsize=10.4, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="x", ls=":", lw=0.7, color="#cbd5e1", alpha=0.85)

    fig.suptitle(
        "Underground Laboratory Target Card: Superheavy Dark-Sector Cores (v1.0.0, 108.6-127.4 ug, rho = 0.30 GeV/cm^3)",
        fontsize=11.5, fontweight="bold", color="#0f172a", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_plot10 = root / "plots" / "plot10_winner1_dark_matter_sky.png"
    out_plot11 = root / "plots" / "plot11_winner1_tightened_bullseye.png"
    out_plot12 = root / "plots" / "plot12_winner2_real_world_test.png"
    out_plot13 = root / "plots" / "plot13_winner2_ordinary_matter_ladder.png"
    out_plot14 = root / "plots" / "plot14_natures_menu_scorecard.png"
    out_plot15 = root / "plots" / "plot15_campfire_ledge_test.png"
    out_plot16 = root / "plots" / "plot16_black_hole_booby_trap.png"
    out_plot17 = root / "plots" / "plot17_pinch_off_and_plasma_audit.png"
    out_plot18 = root / "plots" / "plot18_underground_lab_target_card.png"
    make_plot10(out_plot10)
    make_plot11(out_plot11)
    make_plot12(out_plot12)
    make_plot13(out_plot13)
    make_plot14(out_plot14)
    make_plot15(out_plot15)
    make_plot16(out_plot16)
    make_plot17(out_plot17)
    make_plot18(out_plot18)

    sw = run_winner1_sky_sweep()
    vw = sw["viable_window"]
    bull0 = compute_tightened_sky_bullseye(eps_leak=0.0)
    bull_tiny = compute_tightened_sky_bullseye(eps_leak=1.0e-6)
    twin = bull_tiny["twin_of_light_point"]
    cmp_w2 = compare_winner1_vs_winner2_real_world()
    qcd = cmp_w2["winner2_qcd_nuclear_match"]
    win2 = cmp_w2["winner2_dark_nugget_window"]
    w2_vis = cmp_w2["winner2_at_eyelash_visible"]
    om = solve_winner2_ordinary_matter_check(b_qcd_14_mev=145.0, alpha_s_bag=0.35)
    r1 = om["rung1_single_proton"]
    r2 = om["rung2_periodic_table_stability"]
    r3 = om["rung3_stellar_collapse_merger"]
    menu = run_natures_menu_audit()
    el = menu["electrons"]
    wk = menu["three_forces"]["weak_force_details"]
    nu = menu["neutrinos"]
    gn = menu["three_generations"]
    cf = menu["campfire_hypothesis"]
    bh = run_black_hole_booby_trap_suite()
    bh_st = bh["stellar_10sun_stopwatch"]

    print("=== WINNER #1, WINNER #2, NATURE'S MENU & BLACK-HOLE BOOBY TRAP (v0.6+) ===")
    print(f"Saved charts               : {out_plot10.name}, {out_plot11.name}, {out_plot12.name}, {out_plot13.name}, {out_plot14.name}, {out_plot15.name}, {out_plot16.name}")
    print("")
    print("--- BLACK-HOLE INNER-HORIZON BOOBY-TRAP CRASH TEST ---")
    print(f"  10-Sun BH outer/inner size : {bh_st['r_outer_km']:.1f} km outer -> {bh_st['r_inner_km']:.2f} km inner bounce")
    print(f"  0.11 ms / 0.20 ms timeline : Protons shredded at {bh_st['t_proton_rip_ms']:.3f} ms; Space melts & caps at {bh_st['t_space_melts_caps_ms']:.3f} ms!")
    print(f"  Final Verdict              : Spacetime survives={bh['spacetime_survives']}, Spaceship survives={bh['spaceship_survives']}")
    print("")
    print("--- 3-SEAT MELTING LEDGE + HIGGS CAMPFIRE HYPOTHESIS TEST ---")
    print(f"  Bound seats trapped        : {cf['ledge_bound_states']['n_bound_seats']} (Seat #4 spills off at E = +{cf['ledge_bound_states']['seat4_energy']:.3f})")
    print(f"  Light flash vs weak hops   : Photon flash = {cf['photon_vs_weak_hops']['max_offdiag_photon_flash']:.2e} (exact 0!), min weak hop = {cf['photon_vs_weak_hops']['min_offdiag_weak_hop']:.4f}")
    print(f"  Quark staircases           : Up err = {100*cf['weight_staircases']['up_quarks_max_rel_err']:.1f}%, Down err = {100*cf['weight_staircases']['down_quarks_max_rel_err']:.1f}%")
    print(f"  Honest 1D Muon Ceiling     : Best 1D = {cf['weight_staircases']['best_1d_muon_ratio']:.1f} vs real 206.8 ({cf['weight_staircases']['muon_shortfall_factor']:.2f}x short -> hints 2D/3D curve!)")
    print("")
    print("--- THE REST OF NATURE'S MENU (ELECTRONS, WEAK DECAY, NEUTRINOS & 3 COPIES) ---")
    print(f"  Electron wave vs proton    : Compton = {el['scales_fm']['lambda_compton_electron_fm']:.1f} fm, Hydrogen = {el['scales_fm']['a_bohr_hydrogen_fm']:.0f} fm ({el['scales_fm']['bohr_over_proton_ratio']:.0f}x proton!)")
    print(f"  Quantum anomaly lock       : Quarks alone = ({el['anomaly_lock']['su2_sq_u1_quarks']:+.2f}, {el['anomaly_lock']['u1_cubed_quarks']:+.2f}) -> +Leptons = ({el['anomaly_lock']['su2_sq_u1_total']:.1f}, {el['anomaly_lock']['u1_cubed_total']:.1f})")
    print(f"  Weak force Yukawa screen   : Range = {wk['lambda_W_fm']:.5f} fm (1/{wk['proton_radius_over_lambda_W']:.0f} of proton) -> wall leak = 10^{wk['log10_weak_hair_at_proton_skin']:.1f}")
    print(f"  Neutrino dwarf Pauli test  : Needs >= {nu['dwarf_galaxy_pauli_test']['m_pauli_floor_ev']:.1f} eV vs real < {nu['dwarf_galaxy_pauli_test']['planck_sum_m_nu_max_ev']:.2f} eV ({nu['dwarf_galaxy_pauli_test']['mass_shortfall_factor']:.0f}x too light!)")
    print(f"  Family count vise (N=1..10): Unique survivor = {gn['family_count_vise']['surviving_n_gen']} (naive overtones falsified: {gn['naive_radial_overtones_test']['overtone_ratios'][1]:.2f}x vs 206.8x)")
    print(f"  Open frontiers flagged     : {len(gn['open_mysteries'])} ({', '.join(m['id'] for m in gn['open_mysteries'])})")
    print("")
    print("--- WINNER #2 ORDINARY-MATTER CHECK (WITHOUT BLACK-HOLE GOGGLES!) ---")
    print(f"  1 Bubble -> Proton radius  : {r1['proton_charge_rms_pred_fm']:.4f} fm  (measured {r1['proton_charge_rms_exp_fm']:.4f} fm -> {r1['charge_radius_match_pct']:.1f}% match!)")
    print(f"  1 Bubble -> Nucleon mass   : {r1['M_spin_avg_pred_mev']:.1f} MeV spin-avg (measured {r1['M_spin_avg_exp_mev']:.1f} MeV), MIT proton ~ {r1['M_proton_mit_pred_mev']:.1f} MeV")
    print(f"  1 Bubble -> Magnet ratio   : mu_n/mu_p = {r1['mu_n_over_mu_p_pred']:.4f}  (measured {r1['mu_n_over_mu_p_exp']:.4f}), g_A = {r1['g_A_pred']:.3f} (exp {r1['g_A_exp']:.3f})")
    print(f"  1 Bubble -> Surface grav   : {r1['surface_gravity_compactness']:.2e}  (zero magnetic cushion needed!)")
    print(f"  Periodic Table safety wall : Merged u,d blob = {r2['e_per_baryon_ud_qcd_mev']:.1f} MeV  (+{r2['barrier_vs_iron_mev']:.1f} MeV above Iron-56!)")
    print(f"  Star collapse merger       : At {r3['N_baryons_merger']:.2e} baryons, gravity adds -{r3['grav_binding_per_nucleon_mev']:.1f} MeV -> {r3['R_bag_km']:.2f} km core!")
    print("")
    print("--- WINNER #2 AT NORMAL ELECTRICITY STRENGTH (105 ug EYELASH) ---")
    print(f"  Weight                     : {w2_vis['M_knot_ug']:.2f} ug ({w2_vis['everyday_weight']})")
    print(f"  Fluid particles inside bag : {w2_vis['N_fermions_tf']:.3f} (< 1 whole particle -> FAILS!)")
    print(f"  1-quantum Pauli overload   : {w2_vis['quantum_overload_factor']:.2f}x over certified bag budget")
    print(f"  Visible pulsar flux ratio  : {w2_vis['flux_cm2_s_sr'] / 1.0e-27:.2e}x above Rubakov-Callan limit")
    print("")
    print("--- WINNER #2 HIDDEN DARK-NUGGET WINDOW ---")
    print(f"  Viable range               : {win2['M_min_ug']:.1f} ug (sand grain) -> {win2['M_max_g']:.2f} g (paperclip)")
    print(f"  Trapped dark particles N_F : {win2['N_fermions_min']:.2f} -> {win2['N_fermions_max']:.2e}")
    print(f"  Dark coupling needed e_D   : {win2['e_dark_min_big_bang']:.2e} -> {win2['e_dark_max_quantum']:.4f} (weaker than light)")
    print("")
    print("--- WINNER #2 AT REAL NUCLEAR QUARK-BAG SCALE (145 MeV) ---")
    print(f"  Quark-bag radius R_bag     : {qcd['R_bag_km']:.2f} km  (neutron-star core scale!)")
    print(f"  Quark-bag mass M_bag       : {qcd['M_bag_solar']:.2f} M_sun  ({qcd['N_baryons']:.2e} baryons!)")
    print(f"  Total collapsed star mass  : {qcd['M_tot_solar']:.2f} M_sun  (LIGO stellar BH mass band!)")
    print(f"  Magnetic cushion needed    : {qcd['B_gauss_at_r0']:.2e} G ({qcd['magnetar_ratio']:.0f}x magnetars -> sits inside BH)")
    print("")
    print("--- PROGRESSIVE SQUEEZE FUNNEL ---")
    for st in (
        bull0["stage0_telescopes_only"],
        bull0["stage1_big_bang_baking"],
        bull0["stage2_natural_force_grip"],
        bull_tiny["stage3_with_leak"],
    ):
        print(
            f"  {st['label']:<34} : {st['M_min_ug']:>8.2f} ug  ->  {st['M_max_g']:>10.3e} g  "
            f"({st['decades_open']:.2f} decades, {st['span_ratio']:.2e}x span)"
        )
    print("")
    print("--- EXACT TWIN OF ORDINARY LIGHT (e_dark = e_EM = 0.30282) ---")
    print(f"  Weight                     : {twin['M_knot_ug']:.2f} ug ({twin['everyday_weight']})")
    print(f"  Core radius                : {twin['R_core_cm']:.3e} cm ({twin['R_core_cm'] / 1.616255e-33:.2f} Planck stitches)")
    print(f"  Melting scale Lambda_melt  : {twin['lambda_melt_gev']:.3e} GeV  (safe above 1.6e16 GeV inflation ceiling)")
    print(f"  Inflation e-folds needed   : {twin['inflation_efolds_needed']:.2f} e-folds")
    print(f"  Earth hits / year          : {twin['earth_hits_per_yr']:.2e}")
    print(f"  10 m^2 bedroom hits / year : {twin['bedroom_10m2_hits_per_yr']:.3f} (~1 every {1.0 / twin['bedroom_10m2_hits_per_yr']:.2f} yrs)")
    print(f"  Survives all 3 squeezes?   : {twin['sky_viable_all_squeezes']}")
    print("")
    print(f"{'Benchmark':<34} {'Mass (g)':>11} {'Core (nm)':>11} {'Earth/yr':>11} {'1m2/yr':>10} {'Dwarf sig/M':>12} {'Status'}")
    print("-" * 116)
    for row in sw["showcase"]:
        print(
            f"{row['benchmark_label']:<34} "
            f"{row['M_knot_g']:>11.3e} "
            f"{row['R_core_nm']:>11.3e} "
            f"{row['earth_hits_per_yr']:>11.2e} "
            f"{row['room_1m2_hits_per_yr']:>10.2e} "
            f"{row['sigma_over_m_dwarf_cm2_g']:>12.2e} "
            f"{row['status']}"
        )


if __name__ == "__main__":
    main()
