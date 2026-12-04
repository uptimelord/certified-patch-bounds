# Excluded Extensions, Decoupled Phenomenology, and Open Directions (`v1.0.0`)

> **Scope note:** To keep [`README.md`](README.md) and [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md) strictly focused on the finite-patch Euclidean quantum-gravity bounds, the surviving regular $k = 12$ dark-sector core, and the `v1.0.0` Underground Laboratory Target Card, all **excluded claims**, **decoupled flat-space phenomenology**, and **open theoretical directions** are catalogued separately here with explicit status labels.

---

## 1. Excluded Claim (Not Retained as Derived)

- **Proton-Scale $SU(2)_L$ Clean-Wall Screening (`EXCLUDED`):**
  Earlier drafts evaluated weak-boson Yukawa screening $e^{-R_p/\lambda_W} = 10^{-148.8}$ at the proton charge radius ($R_p = 0.84\text{ fm}$) to argue that $SU(2)_L$ passed the finite-patch clean-wall criterion. That substituted infrared hadron scales for the Planckian cavity boundary: on the actual extremal cavity wall ($R_w \sim 9.5 \times 10^{-20}\text{ fm}$), $m_W R_w = 3.85 \times 10^{-17} \ll 1$, so the $W^\pm$ boson is completely unscreened on the cavity wall and fails the same non-Abelian hair criterion as the `SU(2)` 't Hooft–Polyakov monopole.

---

## 2. Decoupled Standalone Phenomenology (Retained in Code, Not Derived From Cavity Bounds)

The modules [`certified_patch_bounds/winner2_matter_sky.py`](certified_patch_bounds/winner2_matter_sky.py) and [`certified_patch_bounds/natures_menu.py`](certified_patch_bounds/natures_menu.py) remain in the repository and pass all unit tests as **standalone flat-space / particle-physics calculations**, but they are **explicitly decoupled** from the gravitational cavity bounds:

1. **Dirac Fermi-Bag Configuration (`dirac_fermi_bag_knot`) & MIT Proton Bag (`DECOUPLED`):**
   - At the `105 μg` cavity scale, the Dirac Fermi-bag fails its own single-quantum Pauli consistency condition (`N_F_TF = 0.300 < 1` fermion; a single Dirac mode exceeds the certified bag energy budget by `8.2×`), opening a dark-nugget window only at weaker-than-electromagnetic couplings (`300 μg – 3.0 g`).
   - At the QCD proton scale ($B^{1/4} = 145\text{ MeV}$, $R \approx 0.83\text{ fm}$), gravitational compactness is $G m_p / (c^2 R) = 1.09 \times 10^{-39} \approx 0$: gravity drops out completely, so the proton charge-radius match (`0.829 fm`), `+64.4 MeV` Iron-56 stability barrier, and `9.4 km` stellar quark-core merger reflect the 1974 flat-space MIT bag model rather than finite-patch gravitational constraints.
2. **Standard Model `N_gen <= 3` Constraints & 1D Pöschl–Teller Wall Model (`DECOUPLED`):**
   - Combining CKM CP violation ($N_{\mathrm{gen}} \ge 3$), LEP invisible $Z$-width ($N_\nu = 2.984$), and QCD asymptotic freedom ($N_{\mathrm{gen}} \le 8$) is standard particle physics, not derived from spherical cavity boundaries.
   - Testing a 1D $\nu = 3$ Pöschl–Teller wall (`V = -12 sech^2 z`) with a displaced Higgs profile exposed a structural 1D obstruction: smooth 1D potentials hit a **muon mass-ratio ceiling** at `112–153` vs. nature's `206.8` and invert the `V_us` vs. `V_cb` CKM hierarchy.

---

## 3. Open Theoretical and Observational Directions

These topics are **not** claimed as results of this study; they represent open questions for future investigation:

1. **Full Non-Perturbative UV Graviton Scattering and Beyond-Minisuperspace Saddles:**
   Extending finite-patch Stieltjes positivity from stationary spherical minisuperspace saddles ($S^1 \times S^2$) to full dynamical $2 \to 2$ graviton scattering $\hat{S}(E \gtrsim M_{\mathrm{Pl}})$, non-spherical / spinning Kerr–Newman cavity walls, and non-perturbative baby-universe Hilbert-space factorization (Marolf–Maxfield $\alpha$-states).
2. **Baby-Universe and Topology-Change Interpretation of Multi-Boundary Wormholes:**
   Investigating whether the Stieltjes Gram-matrix constraints on connected $n$-boundary Bertotti–Robinson wormholes admit a consistent baby-universe ensemble interpretation once reflex-corner saddles ($\Theta_1 < 0$) and higher-genus topologies ($g \ge 1$) are summed simultaneously.
3. **UV Origin of the Dark Sector ($e_D$, $m_{\gamma_D}$, Visible Portal, and Primordial Monopole / PBH Initial Conditions):**
   Deriving (rather than benchmarking) why a hidden $U(1)_D$ would have $e_D \sim e_{\mathrm{EM}}$, whether an ultra-light dark-photon mass $m_{\gamma_D} \sim 10^{-25}\text{ eV}$ arises naturally in the dual dark-electric branch, and constructing an explicit inflationary UV model producing either $N_{\mathrm{rem}} \approx 21.8$ Kibble dilution or the sparse-accretion ($N_{\mathrm{acc}} \sim \mathcal{O}(1)$) primordial monopole bath plus ultralight PBH spectrum. For the massless magnetic branch (Branch B), any UV visible portal must also respect Dirac quantization with ordinary electrons (pure kinetic mixing leaves an Aharonov–Bohm observable Dirac string for fractional $g_{\mathrm{eff}} = \varepsilon g_{\mathrm{Dirac}}$, whereas string-free magnetic/$\theta$-mixing induces a Witten electric millicharge mapping directly onto Branch A).
4. **Dedicated Cosmological $N$-Body Simulations of Strictly Massless $U(1)_D$ Dark Plasma:**
   While Bullet Cluster crossings accumulate `< 1` e-fold, dedicated dark-plasma PIC / $N$-body simulations of multi-Gyr cold stellar and dark subhalo streams (e.g., GD-1, Pal 5) are needed to test the strictly massless $m_{\gamma_D} = 0$ limit quantitatively against Gaia and Rubin Observatory data.
5. **Broader Gauge-Gravity Unification:**
   Any future attempt to connect finite-patch gravitational bounds to non-Abelian Standard Model forces or fermion family multiplicities must operate consistently at the Planckian cavity scale $R_w$ (via renormalization-group running and non-spherical topology) rather than extrapolating IR proton-scale screening to Planckian walls.
