# Certified Finite-Patch Holography (v0.5) — Plain-English Summary

## The Core Idea: Patches, Wormhole Stitches, & Soft-Core Building Blocks
Instead of guessing rigid pixels at size zero (which breaks gravity and sneaks known constants in by hand), **`certified_patch_bounds`** combines an **outside-in bubble scanner** with **bottom-up `r = 0` building-block prototypes**:

1. **Start on a finite bubble wall, then test real `r = 0` cores inside it.** Wormholes act as the quantum stitches connecting separate patches of space; empty magnetic space without anchor particles breaks quantum probability rules.
2. **Zero borrowed numbers (v0.2–v0.3).** The code derives the heavy-core corner-flip ceiling (`0.967236`) from scratch, squeezes the safe particle mass window **23 times narrower** across 16 bubble shapes, and shows how cosmic expansion shields ultra-weak dark photons once dark energy passes `0.25`.
3. **The Three Unexplored Infinities (v0.4):**
   - **Wall Stiffness (`p → ½ & 500×`):** The divide-by-zero stiffness barrier cancels (`0/0`) into a smooth bridge, and freezing the bubble into a rigid steel shell (`max wobble = 0.0002`) still preserves the wormhole lie detector.
   - **Infinite Dimensions (`4D → 100D → ∞`):** Empty higher-dimensional bubbles mirror 4D bubbles to 11 decimal places, while the smooth-corner cushion **pinches shut at 9 dimensions** (`8D` is the last surviving smooth dimension).
   - **Field Speed Limit (`b_BI → ½`):** Capping electric/magnetic fields at the center without adding new core matter always packs too much weight into zero space and **collapses into a black hole**.
4. **Bottom-Up `r = 0` Building-Block Shootout & Black-Hole Bounce (New in v0.5):**
   - **16-Angle Universal Bullseye (`0.8206 ± 0.47%`):** Requiring **one single fixed particle** (zero retuning!) to pass all 16 differently shaped bubbles locks its weight-to-black-hole ratio inside **`[0.8168, 0.8245]`**. Even a heavy `0.86` particle that passes one bubble fails `4/16` steeper bubbles!
   - **Fuzzy cores & 3-thread braids crack:** A gentle fuzzy core leaks `33.8%` distortion right onto the observer's wall; a textbook 3-thread braided knot (`SU(2)`) hits a **Size-vs-Collapse Catch-22**—when light enough not to collapse, `82%` of its extra braid spills across the observer's wall (`89.6%` error), and shrinking it crushes it into a black hole!
   - **Two `r = 0` building blocks win `16/16`:** (a) a **sharp vacuum phase-melting core** (`< 0.1%` wall leak, `16/16` bubbles passed), and (b) a **spinning-matter "Quantum Bag" core** (`R_bag = 0.285`)! Because ordinary magnetic cores actually *push away* unconfined spinning matter inside the bubble, nature needs a confining vacuum bag—which cleanly lifts an underweight magnetic core (`0.7876`) by `+0.0340` pure spinning-matter weight right into the **`16/16` certified bullseye (`0.8216`)**.
   - **Overloading Past the Black-Hole Limit (`M > 1.0`):** Piling extra weight onto our winning core forms an outer black-hole horizon and an **inner bounce horizon**—replacing the `r = 0` infinity with a completely smooth, finite-curvature **expanding Big-Bang-style core (`f(0) = +1.0`)** (while honestly tracking the inner-horizon blueshift hurdle).

---

## 20-Model Candidate Crash-Tester (260-Digit Precision + Tamper-Proof SHA-256 Seals)

| Candidate Model | Verdict | Plain-English Reason |
| :--- | :--- | :--- |
| `pure_maxwell_4d` | **REJECTED** | Empty flat-space wormhole breaks quantum probability positivity. |
| `pure_em_desitter_subnariai_lam015` | **REJECTED** | Moderate dark energy makes the empty-space wormhole crash even harder. |
| `charge2_only_monopole` | **REJECTED** | Double-charged particles can never fit inside the cavity without violating energy rules. |
| `overweight_core_monopole` | **REJECTED** | Overly heavy core collapses behind a black-hole horizon before fitting inside the wall. |
| `repulsive_boiling_core` | **REJECTED** | Negative-energy core causes empty flat space to boil uncontrollably. |
| `kink_unstable_overmass_monopole` | **REJECTED** | Mass `0.980` exceeds `0.9672` and flips the bubble corner inside-out. |
| `pure_born_infeld_point_geon_b1` | **REJECTED** | Capping the field infinity alone packs too much self-weight and collapses into a black hole. |
| `fuzzy_dielectric_knot_k1` | **REJECTED** | Gentle fuzzy `r = 0` core leaks `33.8%` non-Maxwell distortion onto the observer wall. |
| `braided_su2_knot_om080` | **REJECTED** | 3-thread braided `r = 0` knot spills `89.6%` extra-force hair across the observer wall. |
| `overweight_sharp_knot_m086` | **REJECTED** | Fixed `M = 0.86` sharp core passes 1 bubble yet flips corners inside-out on `4/16` steeper bubbles. |
| `unit_monopole_em` | **CERTIFIED** | Smooth unit magnetic particle (`M = 0.85`) passes single-bubble positivity & stability. |
| `unit_monopole_zero_point_limit` | **CERTIFIED** | Exact minimum-energy boundary particle (`M = 0.7892`) passes every check. |
| `string_dilaton_alpha1` | **CERTIFIED** | 4D string companion field screens the core and cleanly rescues the wormhole. |
| `desitter_monopole_lam015` | **CERTIFIED** | Expanding-universe particle passes both corner stability and probability positivity. |
| `ultraweak_dark_photon_supernariai_lam250` | **CERTIFIED** | Ultra-weak dark photon shielded by cosmic expansion—passes with **zero** magnetic particles. |
| `york_pole_bridge_monopole_p050` | **CERTIFIED** | Unit particle right on the divide-by-zero stiffness bridge (`p = 1/2`) passes cleanly. |
| `high_dim_tangherlini_monopole_d8` | **CERTIFIED** | 8D magnetic brane sits inside the very last smooth-corner window before the `9D` pinch-off. |
| `sharp_phase_melting_knot_k12` | **CERTIFIED** | Smooth `r = 0` sharp phase-melting knot (`M = 0.8206`, `< 0.1%` leak) passes **16/16** bubbles! |
| `dirac_fermi_bag_knot` | **CERTIFIED** | Spinning-matter Dirac bag (`R_bag = 0.285`) + melted core (`M = 0.8216`) passes **16/16** bubbles! |
| `factorized_flat_screen` | **FLAT SCREEN (RANK-1)** | Rigid non-gravitating screen with zero wormholes imposes no constraint on hidden particles. |

---

## How to Run & Verify Everything
```powershell
cd C:\Users\ADMIN\Projects\certified_patch_bounds
pytest -v
python run_benchmarks.py
python audit_adversarial.py
```
Open `dashboard.html` in any browser to explore all 9 interactive tabs and inspect every 260-digit SHA-256 certificate.
