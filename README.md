# Certified Patch Bounds (`v0.9.1`)

**A finite-patch Euclidean quantum-gravity consistency analysis and superheavy dark-sector phenomenology study, including an underground laboratory target card.**

> **Overview:**
> This repository implements a self-contained, numerically verified computational physics study with two tightly coupled components:
> 1. **Finite-Patch Euclidean Quantum-Gravity Bounds:** An $S^1 \times S^2$ York-weighted Einstein–Maxwell–$\Lambda$ consistency analysis using 260-digit centered Stieltjes Hankel $LDL^T$ certificates, one-loop prefactor invariance checks, exact Wick-rotated conformal wall Hessian ($-H_{\mathrm{face}}$) Cholesky certification on convex and reflex-corner saddles, positive-$\Lambda$ Nariai shielding, and outward $r = 0$ ODE/BVP core selection.
> 2. **Superheavy Dark-Sector Phenomenology & Underground Laboratory Target Card:** A phenomenological mapping of the surviving regular, horizonless sub-extremal $k = 12$ phase-melting core ($M \in [108.6,\, 127.4]\,\mu\text{g}$ at $e_D = e_{\mathrm{EM}}$) onto Bullet Cluster scattering and collective dark-plasma bounds, cosmological relic-abundance channels, dynamical black-hole inner-horizon mass inflation, and quantitative falsification thresholds for `JUNO`, `LZ / XENONnT`, paleo-detectors, and `Windchime`-class accelerometer arrays.
>
> Decoupled flat-space phenomenology, excluded extensions, and open theoretical problems are documented separately in [`SPECULATIVE_ROADMAP.md`](SPECULATIVE_ROADMAP.md).
>
> **Author:** Paul Maybituin Odantabao II ([ORCID: 0009-0008-5985-8366](https://orcid.org/0009-0008-5985-8366)) · **License:** [MIT](LICENSE)

---

## 1. Finite-Patch Euclidean Quantum-Gravity Bounds

- **Wormhole Stieltjes Positivity Violation and One-Loop Invariance:** On finite $S^1 \times S^2$ York-weighted cavity walls, $n$-boundary Bertotti–Robinson wormholes obey $I_2 + I_4 = 2I_3$ by 2D Gauss–Bonnet, driving pure 4D Einstein–Maxwell theory to a negative-norm Stieltjes pivot ($D_1 < 0$). Restoring positivity requires a horizonless unit-charge core ($|q| = 1$) obeying the Null Energy Condition ($\sigma = 3M - 2/r_{\min} \ge 0$). Both the pure-Maxwell violation and its unit-charge resolution remain invariant under canonical one-loop prefactors $N_n = (2\pi P)^{1 - n/2}$ and $\mathcal{O}(10)$ perturbations breaking $N_2 N_4 = N_3^2$ by $0.01\times$–$100\times$.
- **Boundary $(\beta, g_1)$ Pinch-Off and Mode-Stable Reflex Corners:** Mapping $M_{\mathrm{kink}}(\beta, g_1) = M_{\mathrm{NEC}}$ demonstrates that an earlier narrow `0.8206` mass interval arose from proximity to the steep-wall convex-kink pinch-off at `(3.5, 2.2428)`. Explicit Wick-rotated Hessian ($-H_{\mathrm{face}}$) Cholesky certification at `(3.5, 2.5)` proves that **reflex-corner monopole saddles ($\Theta_1 < 0$) across $M \in [0.85, 0.98]$ remain strictly mode-stable ($\lambda_{\min} = +1.12 \to +3.06$) and rescue Stieltjes positivity** ($2I_{\mathrm{knot}} - I_2 = -6.82 \to -2.64\,P$). The steep-wall pinch-off closes only the stricter geometric cut $\Theta_1 \ge 0$ (`[0.8527, 0.9573]` on gentle walls), leaving the full sub-extremal horizonless window open up to $\hat{M} < 1$.
- **Outward $r = 0$ Regular Core Selection:** Across $\hat{M} \in [0.85, 1.0)$, fuzzy $k = 1$ cores (`>25%` wall distortion), gravitating `SU(2)` 't Hooft–Polyakov monopoles (`89.6%` non-Abelian hair leak), and unconfined TOV Fermi gases violate the cavity boundary conditions. The surviving regular solution is the **sharp $k = 12$ phase-melting core** (`sharp_phase_melting_knot_k12`): a WEC/NEC-consistent nonlinear-electrodynamics core with `< 0.1%` Maxwell wall deviation and a smooth de Sitter center ($f(0) = 1$, finite Kretschmann curvature).

---

## 2. Superheavy Dark-Sector Phenomenology & Underground Laboratory Target Card (`v0.9.1`)

Embedded in a hidden dark $U(1)_D$ gauge sector at benchmark coupling $e_D = e_{\mathrm{EM}} = 0.302822$, the $k = 12$ phase-melting core lies in the mass window **$M \in [108.6,\, 127.4]\,\mu\text{g}$** (`108.6–121.9 μg` convex gentle-wall subset, extending to `127.4 μg` as $\hat{M} \to 1^-$ with mode-stable reflex corners):

- **Fixed Force-to-Gravity Ratio and Collective Plasma Stability:** $F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1/\hat{M}^2 \in (1.0,\, 1.38]$ independently of $e_D$. In 50/50 charge-neutral halos, two-body transfer scattering is negligible ($\sigma_T/M \ll 10^{-14}\,\mathrm{cm^2/g}$) and Bullet Cluster collective dark-plasma growth remains below `1` e-fold (`0.82` warm two-stream, `0.034` Weibel vs. `10–20` required for nonlinear drag). Optional ultra-light $m_{\gamma_D} = 10^{-25}\text{ eV}$ screening (`63.95 pc`, $m_{\gamma_D} R_w = 4.8\times 10^{-53}$) operates cleanly in the **electric-magnetic dual dark-electric branch** without Abelian–Higgs magnetic flux tubes.
- **Cosmological Relic-Abundance Channels ($\Omega_{\mathrm{DM}} h^2 = 0.120$):** Adiabatic inflationary gravitational production is excluded ($M/H_{\mathrm{inf}} \gtrsim 10^6$). Two viable channels remain: (1) late-inflation Kibble dilution ($N_{\mathrm{rem}} \approx 21.8$ e-folds before inflation ends) and (2) BBN-safe evaporated ultralight primordial black holes ($1\text{–}10^8\text{ g}$, $\tau < 1\text{ ms}$) that halt at unit-charge $|q_D| = 1$ remnants in the sparse-accretion regime ($N_{\mathrm{acc}} \sim \mathcal{O}(1)$) via Poisson $\pm\sqrt{N_{\mathrm{acc}}}$ monopole capture (naturally yielding 50/50 neutrality).
- **Dynamical Black-Hole Inner Horizon ($M > 1$):** Overloading the $k = 12$ core past $M > 1$ cures the $r = 0$ singularity smoothly, while infalling perturbations drive inner-horizon mass inflation that exceeds nuclear-dissociation tidal curvature at `0.110 ms` and saturates smoothly at the core melting ceiling at `0.201 ms` in a 10-solar-mass black hole.

### Underground Laboratory Target Card ($\rho_{\mathrm{DM}} = 0.30\,\mathrm{GeV/cm^3}$, $v_0 = 220\text{ km/s}$, $\langle v \rangle = 260\text{ km/s}$)
Local number density $n = 4.20\text{–}4.92 \times 10^{-21}\,\mathrm{cm^{-3}}$, mean inter-core spacing **`58.8–62.0 km` (`60.4 km` midpoint)**, isotropic crossing flux $\Phi = 0.0344\text{–}0.0404\,\mathrm{m^{-2}\,yr^{-1}}$, Earth diameter fractional energy loss `< 3e-5` even at $\varepsilon = 1$ (full $4\pi$ Earth transparency). Low-velocity ($v/v_{\mathrm{Bohr}} = 0.119 \ll 1$) stopping uses Lindhard–Scharff electronic plus screened Thomas–Fermi nuclear elastic stopping (**Branch A: dual dark-electric**) and Ahlen–Kinoshita electronic plus nuclear magnetic-dipole stopping (**Branch B: dark-magnetic**). *Branch B Dirac-string caveat:* under pure kinetic mixing with a massless dark photon, a fractional visible magnetic charge $g_{\mathrm{eff}} = \varepsilon g_{\mathrm{Dirac}}$ violates Dirac quantization with ordinary electrons (yielding an observable Aharonov–Bohm Dirac string); a string-free visible portal instead requires magnetic/$\theta$-mixing, inducing a standard electric millicharge that maps directly onto **Branch A**.

| Experiment | $A_{\mathrm{proj}}$ | Expected Transits | Branch A $\varepsilon_{\min}$ | Branch B $\varepsilon_{\min}$ (AK) | 90% CL Falsification Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **JUNO Optimistic Floor** (`17.7 m` CH2, `1.0 MeV_ee`, 5 yr) | `984.2 m²` | **`170–199`** | **`1.18 × 10⁻³`** | **`4.69 × 10⁻³`** | **Optimistic floor** (gap-free elec + zero dark noise) |
| **JUNO Conservative** (`17.7 m` CH2, `20 MeV_ee`, 5 yr) | `984.2 m²` | **`170–199`** | **`1.28 × 10⁻²`** | *Not reached* (`ε ≤ 0.1`) | **Conservative 5-yr falsifier** (quenched nuclear recoils only; beats `~49k` PMT dark hits & `0.77 eV < 4 eV` gap) |
| **LZ / XENONnT Inner TPC** (5 yr) | `1.7 m²` | `0.29–0.34` | *Flux-limited* (`7.4e-4` energy) | *Flux-limited* (`1.6e-3` energy) | Needs `~36 yr` or XLZD for `≥ 2.3` hits |
| **LZ Gd-LS Outer Detector** (5 yr) | `12.8 m²` | `2.20–2.59` | **`2.58 × 10⁻³`** (opt.) | **`1.02 × 10⁻²`** (opt.) | Clears `≥ 2.3` across convex `[108.6, 121.9] μg` |
| **LZ / XENONnT Water Veto** (5 yr) | `57.9 m²` | `10.0–11.7` | *Blind* | *Blind* | Zero Cherenkov light ($\beta = 8.7\times 10^{-4} \ll 0.75$) |
| **Paleo Mica (Classic Etch, 500 Myr)** | `50 cm²` | `86k–101k` | *Not reached* (`ε ≤ 0.1`) | *Not reached* (`ε ≤ 0.1`) | Below `6,800 MeV/cm` chemical-etch gate |
| **Paleo Nano-Track (500 Myr)** | `50 cm²` | `86k–101k` | **`9.55 × 10⁻³`** | *Not reached* (`ε ≤ 0.1`) | **Active Branch A falsifier** (`≥ 0.1 MeV/cm` nuc) |
| **Windchime `1 m³` Array** (`ε = 0`, 5 yr) | `1.5 m²` | `0.26–0.30` | `0` *(pure gravity)* | `0` *(pure gravity)* | Needs `~3.0 m` cube & sub-SQL array (`Δv = 5.6–6.5×10⁻¹⁹ cm/s` at `b = 1 cm`) |

---

## 3. Reproducibility & Verification

- **Standalone Numerical Verifier:** Copy and run the self-contained 11-check Python script in Appendix A of [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) (`python -I -W error`, zero repository dependencies).
- **Automated Repository Test Suite (`93` tests, zero warnings):**

```bash
pip install -e .

# Run pinch-off, reflex-corner Hessian, 1-loop, dark-plasma, and lab target-card tests
pytest tests/test_patch_bounds.py -k "v07 or v08 or v09" -v -W error

# Full 93-test verification suite
pytest tests/test_patch_bounds.py -v -W error

# Regenerate dark-sector and underground target-card figures
python -W error run_sky_explorer.py
```

---

## 4. Repository Structure

- [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) & [`TECHNICAL_NOTE.pdf`](TECHNICAL_NOTE.pdf) — Self-contained `v0.9.1` technical note (Markdown + typeset PDF), scope-boundary ledger, Underground Laboratory Target Card, and zero-dependency 11-check Python verification script.
- [`SPECULATIVE_ROADMAP.md`](SPECULATIVE_ROADMAP.md) — Separated record of excluded extensions, decoupled flat-space phenomenology, and open theoretical directions.
- [`certified_patch_bounds/`](certified_patch_bounds/) — Core Python modules (`wall.py`, `mode_stability.py`, `gram_certificates.py`, `desitter.py`, `super_nariai.py`, `three_infinities.py`, `building_blocks.py`, `dark_matter_sky.py`, `black_hole_booby_trap.py`, `underground_target_card.py`).
- [`tests/test_patch_bounds.py`](tests/test_patch_bounds.py) — All 93 automated verification tests (including certificate integrity checks).
- [`plots/`](plots/) — Figures `plot1` through `plot18` (including `plot17_pinch_off_and_plasma_audit.png` and `plot18_underground_lab_target_card.png`).
- [`certificates.json`](certificates.json) & [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt) — Machine-verifiable 260-digit certificates and `SHA-256` checksums.
