# Certified Patch Bounds (`v1.0.0`)

**A finite-patch Euclidean quantum-gravity consistency analysis and superheavy dark-sector phenomenology study, including an underground laboratory target card.**

> **Overview:**
> This repository implements a self-contained, numerically verified computational physics study with two tightly coupled components:
> 1. **Finite-Patch Euclidean Quantum-Gravity Bounds:** An $S^1 \times S^2$ York-weighted Einstein–Maxwell–$\Lambda$ consistency analysis using 260-digit centered Stieltjes Hankel $LDL^T$ certificates, one-loop prefactor invariance checks (at $P = 25$ and benchmark $P_0 = 1/(8\alpha_{\mathrm{EM}}) = 17.13$), continuum-normalized Wick-rotated conformal wall Hessian ($-H_{\mathrm{face}} / \Delta u$) Cholesky certification on convex and reflex-corner saddles, positive-$\Lambda$ Nariai shielding, and outward $r = 0$ ODE/BVP core selection.
> 2. **Superheavy Dark-Sector Phenomenology & Underground Laboratory Target Card:** A phenomenological mapping of the surviving regular, horizonless sub-extremal $k = 12$ phase-melting core ($M \in [108.6,\, 127.4]\,\mu\text{g}$ at $e_D = e_{\mathrm{EM}}$) onto Bullet Cluster scattering and collective dark-plasma bounds, cosmological relic-abundance channels, inner-horizon UV-cutoff timescales, and model-independent falsification thresholds ($Z_1 = q_{\mathrm{eff}}/e_{\mathrm{EM}}$ and $\varepsilon$) for `JUNO`, `LZ / XENONnT`, paleo-detectors, and `Windchime`-class accelerometer arrays.
>
> Decoupled flat-space phenomenology, excluded extensions, and open theoretical problems are documented separately in [`SPECULATIVE_ROADMAP.md`](SPECULATIVE_ROADMAP.md).
>
> **Author:** Paul Maybituin Odantabao II ([ORCID: 0009-0008-5985-8366](https://orcid.org/0009-0008-5985-8366)) · **License:** [MIT](LICENSE)

---

## 1. Finite-Patch Euclidean Quantum-Gravity Bounds

- **Wormhole Stieltjes Positivity Violation and One-Loop Invariance:** On finite $S^1 \times S^2$ York-weighted cavity walls, $n$-boundary Bertotti–Robinson wormholes obey $I_2 + I_4 = 2I_3$ by 2D Gauss–Bonnet, driving pure 4D Einstein–Maxwell theory to a negative-norm Stieltjes pivot ($D_1 < 0$). Restoring positivity requires a horizonless unit-charge core ($|q| = 1$) obeying the Null Energy Condition ($\sigma = 3M - 2/r_{\min} \ge 0$). Both the pure-Maxwell violation and its unit-charge resolution remain invariant at $P = 25$ and benchmark $P_0 = 1/(8\alpha_{\mathrm{EM}}) = 17.13$ under canonical one-loop prefactors $N_n = (2\pi P)^{1 - n/2}$ and $\mathcal{O}(10)$ perturbations breaking $N_2 N_4 = N_3^2$ by $0.01\times$–$100\times$.
- **Boundary $(\beta, g_1)$ Pinch-Off and Continuum-Normalized Reflex Corners:** Mapping $M_{\mathrm{kink}}(\beta, g_1) = M_{\mathrm{NEC}}$ demonstrates that an earlier narrow `0.8206` mass interval arose from proximity to the steep-wall convex-kink pinch-off at `(3.5, 2.2428)`. Explicit continuum-normalized Wick Hessian ($-H_{\mathrm{face}} / \Delta u$) Cholesky certification at `(3.5, 2.5)` proves that **reflex-corner monopole saddles ($\Theta_1 < 0$) across $M \in [0.85, 0.98]$ remain strictly radial-wall mode-stable ($\lambda_{\min} = +31.9 \to +87.4$, `0.04%` grid-converged across $n_{\mathrm{grid}} = 51 \to 101$) and rescue Stieltjes positivity** ($2I_{\mathrm{knot}} - I_2 = -6.82 \to -2.64\,P$). *(Scope: certifies 1D spherically symmetric radial-wall modes at fixed bulk RN geometry and fixed joints, not $\ell \ge 2$ angular ripples or coupled bulk graviton/gauge fluctuations.)* The steep-wall pinch-off closes only the stricter geometric cut $\Theta_1 \ge 0$ (`[0.8527, 0.9573]` on gentle walls), leaving the full sub-extremal horizonless window open up to $\hat{M} < 1$.
- **Outward $r = 0$ Regular Core Selection:** Across $\hat{M} \in [0.85, 1.0)$, fuzzy $k = 1$ cores (`>25%` wall distortion), gravitating `SU(2)` 't Hooft–Polyakov monopoles (`89.6%` non-Abelian hair leak), and unconfined TOV Fermi gases violate the cavity boundary conditions. The surviving regular solution is the **sharp $k = 12$ phase-melting core** (`sharp_phase_melting_knot_k12`): a WEC/NEC-consistent nonlinear-electrodynamics core with `< 0.1%` Maxwell wall deviation and a smooth de Sitter center ($f(0) = 1$, finite Kretschmann curvature).

---

## 2. Superheavy Dark-Sector Phenomenology & Underground Laboratory Target Card (`v1.0.0`)

Embedded in a hidden dark $U(1)_D$ gauge sector at benchmark coupling $e_D = e_{\mathrm{EM}} = 0.302822$ ($P_0 = 17.13$), the $k = 12$ phase-melting core lies in the mass window **$M \in [108.6,\, 127.4]\,\mu\text{g}$** (`108.6–121.9 μg` convex gentle-wall subset, extending to $M_{\mathrm{ext}} = 127.39\,\mu\text{g}$ as $\hat{M} \to 1^-$ with mode-stable reflex corners):

- **Fixed Force-to-Gravity Ratio and Collective Plasma Stability:** $F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1/\hat{M}^2 \in (1.0,\, 1.38]$ independently of $e_D$. In 50/50 charge-neutral halos, two-body transfer scattering is negligible ($\sigma_T/M \ll 10^{-14}\,\mathrm{cm^2/g}$), Heaviside–Lorentz plasma frequency $\omega_p = \sqrt{n_{\mathrm{DM}} g_D^2 / M_{\mathrm{core}}} = \sqrt{4\pi G\rho_{\mathrm{DM}}/\hat{M}^2}$, and Bullet Cluster collective dark-plasma growth remains below `1` e-fold (`0.82` warm two-stream, conservative under Vlasov–Poisson Landau damping at $\sigma_v/v_0 = 0.5$; `0.034` Weibel vs. `10–20` required for nonlinear drag). Optional ultra-light $m_{\gamma_D} = 10^{-25}\text{ eV}$ screening (`63.95 pc`, $m_{\gamma_D} R_w = 4.8\times 10^{-53}$) avoids Abelian–Higgs magnetic flux tubes on the dual dark-electric branch, though preserving $M \in [108.6, 127.4]\,\mu\text{g}$ fixes $q_D = 2\pi/e_{\mathrm{EM}} \approx 68.5\,e_{\mathrm{EM}}$ ($\alpha_D^{\mathrm{dual}} \approx 34.3$, placing perturbative screening in a strongly coupled regime).
- **Cosmological Relic-Abundance Channels ($\Omega_{\mathrm{DM}} h^2 = 0.120$):** Adiabatic inflationary gravitational production is excluded ($M/H_{\mathrm{inf}} \gtrsim 10^6$). Late-inflation Kibble dilution ($N_{\mathrm{rem}} \approx 21.8$ e-folds before inflation ends) is viable with tuned transition timing. Evaporated ultralight primordial black holes ($1\text{–}10^8\text{ g}$, $\tau < 1\text{ ms}$) halting via sparse Poisson $\pm\sqrt{N_{\mathrm{acc}}}$ monopole capture require a sub-dominant Channel 2 monopole bath that remains below $\Omega_{\mathrm{DM}} h^2 = 0.120$ while supplying $N_{\mathrm{acc}} \sim \mathcal{O}(1)$ captures; multi-charge remnants ($|Q_D| \ge 2$) remain extremal RN black holes ($F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1$) rather than horizonless cores.
- **Inner-Horizon UV-Cutoff Timescale ($M > 1$):** Overloading the $k = 12$ core past $M > 1$ cures the static $r = 0$ singularity smoothly; truncating uncapped Poisson–Israel advanced-time growth at $K_{\mathrm{melt}}$ in a 10-solar-mass black hole exceeds nuclear-dissociation tidal curvature at `0.110 ms` and reaches an effective UV-cutoff saturation timescale of `0.201 ms` (not a full nonlinear backreacted GR evolution).

### Underground Laboratory Target Card ($\rho_{\mathrm{DM}} = 0.30\,\mathrm{GeV/cm^3}$, $v_0 = 220\text{ km/s}$, $\langle v \rangle = 260\text{ km/s}$)
Local number density $n = 4.20\text{–}4.92 \times 10^{-21}\,\mathrm{cm^{-3}}$, mean inter-core spacing **`58.8–62.0 km` (`60.4 km` midpoint)**, isotropic crossing flux $\Phi = 0.0344\text{–}0.0404\,\mathrm{m^{-2}\,yr^{-1}}$, Earth diameter fractional energy loss `< 3e-5` even at $Z_1 = 1$ (full $4\pi$ Earth transparency). Low-velocity ($v/v_{\mathrm{Bohr}} = 0.119 \ll 1$) stopping uses Lindhard–Scharff electronic plus screened Thomas–Fermi nuclear elastic stopping with species-split $\text{CH}_2$ Birks quenching ($q_{\mathrm{nr}}(^{1}\text{H}) = 0.12$, $q_{\mathrm{nr}}(^{12}\text{C}) = 0.04$) for **Branch A** (model-independent effective visible millicharge **$Z_1 = q_{\mathrm{eff}}/e_{\mathrm{EM}}$**, mapping to $Z_1 = \theta/(2\pi)$ on a weakly coupled magnetic monopole via the Witten-effect portal, or $Z_1 = \varepsilon_{\mathrm{kin}}/(2\alpha_{\mathrm{EM}}) \approx 68.5\,\varepsilon_{\mathrm{kin}}$ on a strongly coupled dual dark-electric core) and Ahlen–Kinoshita electronic plus nuclear magnetic-dipole stopping for **Branch B** (dark-magnetic $g_{\mathrm{eff}} = \varepsilon g_{\mathrm{Dirac}}$, subject to the Dirac-string quantization caveat that maps string-free $\theta$-mixing directly onto Branch A).

| Experiment | $A_{\mathrm{proj}}$ | Expected Transits | Branch A $Z_{1,\min}$ ($q_{\mathrm{eff}}/e_{\mathrm{EM}}$) | Branch B $\varepsilon_{\min}$ (AK) | 90% CL Falsification Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **JUNO Optimistic Floor** (`17.7 m` CH2, `1.0 MeV_ee`, 5 yr) | `984.2 m²` | **`170–199`** | **`1.23 × 10⁻³`** | **`4.69 × 10⁻³`** | **Optimistic floor** (gap-free elec + zero dark noise) |
| **JUNO Conservative** (`17.7 m` CH2, `20 MeV_ee`, 5 yr) | `984.2 m²` | **`170–199`** | **`1.72 × 10⁻²`** | *Not reached* (`ε ≤ 0.1`) | **Conservative 5-yr falsifier** (`q_H=0.12, q_C=0.04` nuc only; beats `~49k` PMT dark hits & `0.77 eV < 4 eV` gap) |
| **LZ / XENONnT Inner TPC** (5 yr) | `1.7 m²` | `0.29–0.34` | *Flux-limited* (`7.4e-4` energy) | *Flux-limited* (`1.6e-3` energy) | Needs `~36 yr` or XLZD for `≥ 2.3` hits |
| **LZ Gd-LS Outer Detector** (5 yr) | `12.8 m²` | `2.20–2.59` | **`2.69 × 10⁻³`** (opt.) | **`1.02 × 10⁻²`** (opt.) | Clears `≥ 2.3` across convex `[108.6, 121.9] μg` |
| **LZ / XENONnT Water Veto** (5 yr) | `57.9 m²` | `10.0–11.7` | *Blind* | *Blind* | Zero Cherenkov light ($\beta = 8.7\times 10^{-4} \ll 0.75$) |
| **Paleo Mica (Classic Etch, 500 Myr)** | `50 cm²` (`100 cm² slab`) | `86k–101k` | *Not reached* (`Z_1 ≤ 0.1`) | *Not reached* (`ε ≤ 0.1`) | Below `6,800 MeV/cm` chemical-etch gate |
| **Paleo Nano-Track (500 Myr)** | `50 cm²` (`100 cm² slab`) | `86k–101k` | **`9.55 × 10⁻³`** | *Not reached* (`ε ≤ 0.1`) | **Active Branch A falsifier** (`≥ 0.1 MeV/cm` nuc) |
| **Windchime `1 m³` Array** (`ε = 0`, 5 yr) | `1.5 m²` | `0.26–0.30` | `0` *(pure gravity)* | `0` *(pure gravity)* | Needs `~3.0 m` cube & sub-SQL array (`Δv = 5.6–6.5×10⁻¹⁹ cm/s` at `b = 1 cm`) |

---

## 3. Reproducibility & Verification

- **Standalone Numerical Verifier:** Copy and run the self-contained 11-check Python script in Appendix A of [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) (`python -I -W error`, zero repository dependencies).
- **Automated Repository Test Suite (`94` tests, zero warnings):**

```bash
pip install -e .

# Run pinch-off, continuum Hessian, 1-loop (P=25 & P=17.13), dark-plasma, and lab target-card tests
pytest tests/test_patch_bounds.py -k "v07 or v08 or v09 or v100" -v -W error

# Full 94-test verification suite
pytest tests/test_patch_bounds.py -v -W error

# Regenerate dark-sector and underground target-card figures
python -W error run_sky_explorer.py
```

---

## 4. Repository Structure

- [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) & [`TECHNICAL_NOTE.pdf`](TECHNICAL_NOTE.pdf) — Self-contained `v1.0.0` technical note (Markdown + typeset PDF), scope-boundary ledger, Underground Laboratory Target Card, and zero-dependency 11-check Python verification script.
- [`SPECULATIVE_ROADMAP.md`](SPECULATIVE_ROADMAP.md) — Separated record of excluded extensions, decoupled flat-space phenomenology, and open theoretical directions.
- [`certified_patch_bounds/`](certified_patch_bounds/) — Core Python modules (`wall.py`, `mode_stability.py`, `gram_certificates.py`, `desitter.py`, `super_nariai.py`, `three_infinities.py`, `building_blocks.py`, `dark_matter_sky.py`, `black_hole_booby_trap.py`, `underground_target_card.py`).
- [`tests/test_patch_bounds.py`](tests/test_patch_bounds.py) — All 94 automated verification tests (including certificate integrity checks).
- [`plots/`](plots/) — Figures `plot1` through `plot18` (including `plot17_pinch_off_and_plasma_audit.png` and `plot18_underground_lab_target_card.png`).
- [`certificates.json`](certificates.json) & [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt) — Machine-verifiable 260-digit certificates and `SHA-256` checksums.
