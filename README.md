# Certified Patch Bounds (`v0.6.0`)

**Finite-Patch Gravitational Stability, Regular `r = 0` Cores, and Real-Sky Dark-Matter & Ordinary-Matter Benchmarks**

> **Priority & Cryptographic Ledger Notice:** Every file in this snapshot is fingerprinted in [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt), and every candidate-theory certificate in [`certificates.json`](certificates.json) carries an independent 260-digit centered Stieltjes LDLT verification and `SHA-256` hash.
>
> **Copyright (c) 2026 uptimelord. All rights reserved.**

---

## Plain-English Overview

Starting from a single physical requirement—**gravity may not blow up to an infinite singularity at `r = 0`, and finite closed bubble walls surrounding a core must remain stable without buckling**—this repository crash-tests **20 candidate gravitational core models** across **16 independent finite bubble walls** and verifies every result with high-precision algebraic certificates and tamper checks.

### Headline Certified Findings

1. **Universal 16-Wall Stability Bullseye (`M_hat = 0.82062 ± 0.47%`):**
   - **18 of 20** candidate designs fail (fuzzy `k = 1` tails leak `33.8%` at the wall; unscreened braided `SU(2)` leaks `89.6%` non-Abelian hair; overweight cores `M = 0.86` form reflex kinks on steep walls; unconfined spin-1/2 matter is repelled or collapses).
   - Exactly **two** regular `r = 0` building blocks pass **16/16** walls (`CERTIFIED_GRAVITATIONAL`):
     - **Winner #1 (`sharp_phase_melting_knot_k12`):** A pure, horizonless melted-vacuum core (`M_hat = 0.82062`, `a_hat = 0.80620`, `< 0.1%` wall leak). Overloading it past `M > 1` produces outer and inner horizons that bounce smoothly back to a regular de Sitter center `f(0) = +1` with finite curvature.
     - **Winner #2 (`dirac_fermi_bag_knot`):** Relativistic Dirac fermions sealed inside a sharp-walled vacuum bag (`R_bag = 0.285`, `p = rho_f / 3 - B = 0`).

2. **Winner #1 Real-Sky Dark-Matter Test — The "Eyelash Bullseye" (`32 – 105 μg`):**
   - **Fixed Force-to-Gravity Ratio Theorem:** `F_dark_mag / F_grav = 1 / M_hat^2 = 1.485x` independent of coupling `e_dark`, keeping colliding-galaxy and dwarf-galaxy drag (`sigma_T / M`) over `100 trillion x` below the `1 cm^2/g` ceiling.
   - **Progressive 3-Squeeze Funnel:**
     - Sky telescopes + Planck stitch floor: `22.15 μg -> 10^22 g` (`26.65` decades).
     - `+ Big Bang Baking` (melting scale `>= 1.6e16 GeV` inflation ceiling): `22.15 μg -> 4.46 g` (`5.30` decades).
     - `+ Normal Force Grip` (Standard Model gauge range `[e_EM, e_s]`): **`26.0 -> 104.5 μg`** (`4.0x` span).
     - `+ Tiny Dark-Light Leak (10^-6)`: **`32.2 -> 104.5 μg`** (`3.2x` bullseye!).
   - At the **exact twin of ordinary electromagnetism (`e_dark = e_EM = 0.30282`)**, each dark-matter knot weighs **`104.5 μg`** (one human eyelash), with roughly **1 knot drifting through a `10 m^2` bedroom every `2.1` years**—right inside the reach of next-generation underground liquid-xenon detectors and quantum gravitational accelerometer arrays.

3. **Winner #2 Ordinary-Matter Ladder — 1 Proton -> Periodic Table -> Dead-Star Core:**
   - Without black-hole compactness imposed, a single Winner #2 bubble (`3` quarks, nuclear bag scale `B^{1/4} = 145 MeV`) has surface gravity `1.09 x 10^-39` (zero magnetic cushion needed) and matches the real proton's RMS charge radius to **`98.5%`** (`0.829` vs `0.8414 fm`), spin-averaged nucleon mass to **`100.0%`** (`1085 MeV`), and neutron/proton magnetic ratio to **`97.3%`**.
   - Charge-neutral bulk `(u, d)` quark matter sits **`+64.4 MeV`** per nucleon *above* Iron-56 (`994.8` vs `930.4 MeV`), keeping Periodic Table atoms separate until dead-star collapse (`1.13 x 10^57` baryons, `-67.1 MeV` gravity squeeze) merges them into a **`9.40 km`** stellar quark core.

4. **The Rest of Nature's Menu (`natures_menu.py`):**
   - The `1%` clean-wall rule leaves **three** surviving force blueprints: open Abelian `U(1)` (light & eyelash dark matter), sharp bag-sealed `SU(3)_C` (strong nuclear protons), and short-range Yukawa-screened `SU(2)_L` (`10^-149` leak at the proton skin -> weak decay).
   - Anomaly cancellation pairs every 3-color `(u, d)` quark doublet with one free electron (puffed out to a `52,918 fm` Hydrogen cloud) and one ghost neutrino (over `2,000x` too light for dwarf-galaxy Pauli packing, preserving Winner #1's dark-matter role).
   - Naive radial bag overtones are cleanly **falsified** (`1 : 2.64 : 4.20` vs real `1 : 206.8 : 3,477.2`), while a two-sided consistency vise pinches family count onto **`N_gen = 3`**—with **3 honest open frontiers** explicitly documented (geometric origin of `3`, exact fermion weight staircase, and the `246 GeV` electroweak hierarchy).

---

## Quickstart & Verification

```bash
pip install -e .

# Fast real-world, dark-matter, ordinary-matter & Nature's Menu checks (~3 seconds, 19 tests)
pytest tests/test_patch_bounds.py -k "dark_matter or winner2 or menu" -v -W error

# Full 75-test certified verification suite (zero warnings)
pytest tests/test_patch_bounds.py -v -W error

# Regenerate real-sky, Winner #2, and Nature's Menu charts (plot10 - plot14, ~8 seconds)
python -W error run_sky_explorer.py

# Full 20-model ODE benchmark & certificate suite + adversarial tamper audit
python -W error run_benchmarks.py
python -W error audit_adversarial.py
```

---

## Repository Map

- [`certified_patch_bounds/`](certified_patch_bounds/) — Core Python package:
  - `wall.py`, `mode_stability.py`, `core_inversion.py`, `gram_certificates.py`, `multivar_dilaton.py`, `desitter.py`, `super_nariai.py`, `three_infinities.py`, `building_blocks.py`, `crash_tester.py`
  - `dark_matter_sky.py` — Winner #1 real-sky tests & 3-squeeze Eyelash Bullseye
  - `winner2_matter_sky.py` — Winner #2 real-world exam & Ordinary-Matter Proton-to-Star ladder
  - `natures_menu.py` — Electrons, 3-force wall classification, neutrinos, and `N_gen = 3` vise
- [`tests/test_patch_bounds.py`](tests/test_patch_bounds.py) — 75 automated pytest checks (including 8 cryptographic tamper-forgery tests).
- [`plots/`](plots/) — 14 publication-grade figures (`plot1` through `plot14`).
- [`dashboard.html`](dashboard.html) & [`explorers/`](explorers/) — Standalone interactive HTML explorers (zero external dependencies; open directly in any browser).
- [`MATH_SPEC.md`](MATH_SPEC.md) & [`PLAIN_ENGLISH_SUMMARY.md`](PLAIN_ENGLISH_SUMMARY.md) — Formal mathematical specification and plain-language walkthrough.
- [`certificates.json`](certificates.json), [`results.json`](results.json), [`audit_adversarial_results.json`](audit_adversarial_results.json) — Machine-verifiable benchmark & audit artifacts.
- [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt) — Deterministic `SHA-256` fingerprint ledger of all files in `v0.6.0`.
