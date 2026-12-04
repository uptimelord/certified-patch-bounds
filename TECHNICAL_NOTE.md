# Finite-Patch Euclidean Quantum-Gravity Bounds and Superheavy Dark-Sector Core Phenomenology (`v1.0.0`)

**Paul Maybituin Odantabao II** · ORCID: [0009-0008-5985-8366](https://orcid.org/0009-0008-5985-8366) · Technical Note `v1.0.0` (2026-12-05)

## Abstract
We formulate and numerically certify an outside-in finite-patch Euclidean quantum-gravity consistency analysis on $S^1 \times S^2$ York-weighted cavity boundaries in four-dimensional Einstein–Maxwell–$\Lambda$ theory, paired with a downstream phenomenological study of the surviving regular horizonless core. Using 260-digit centered Stieltjes Hankel $LDL^T$ decompositions, we confirm that pure four-dimensional Einstein–Maxwell theory exhibits a negative-norm quantum positivity violation driven by $n$-boundary Bertotti–Robinson wormholes, and show that both the pure-Maxwell instability and its unit-charge monopole resolution remain invariant at $P = 25$ and at the benchmark coupling $P_0 = 1/(8\alpha_{\mathrm{EM}}) = 17.13$ under canonical one-loop prefactors $N_n = (2\pi P)^{1 - n/2}$ and $\mathcal{O}(10)$ perturbations breaking $N_2 N_4 = N_3^2$. Mapping the $(\beta, g_1)$ boundary parameter space shows that an earlier narrow `0.47%` mass interval at $(3.5, 2.2)$ arose from proximity to the convex-corner pinch-off curve $g_{1,\mathrm{pinch}}(3.5) = 2.2428$; however, explicit Cholesky certification of the continuum-normalized Wick-rotated conformal wall Hessian $-H_{\mathrm{face}} / \Delta u$ at $(3.5, 2.5)$ demonstrates that reflex-corner monopole saddles ($\Theta_1 < 0$) across $M \in [0.85, 0.98]$ remain strictly radial-wall mode-stable ($\lambda_{\min} = +31.9 \to +87.4$, grid-converged to `0.04%`), canonically convex, NEC-consistent, and Stieltjes-positive, leaving the physical sub-extremal horizonless window open up to $\hat{M} < 1$ (with the gentle convex-wall subset $\hat{M} \in [0.8527, 0.9573]$). Outward $r = 0$ integration selects a sharp nonlinear-electrodynamics phase-melting core ($k = 12$) with `< 0.1%` wall distortion and a regular de Sitter center. Embedded in a hidden $U(1)_D$ sector at $e_D = e_{\mathrm{EM}}$, this core sits at $M \in [108.6,\, 127.4]\,\mu\text{g}$ with fixed dark-to-gravitational force ratio $F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1/\hat{M}^2 \in (1.0, 1.38]$, survives Bullet Cluster two-body and collective dark-plasma bounds (`< 1` e-fold), admits constrained early-universe relic channels, exhibits a sub-millisecond UV-cutoff inner-horizon curvature timescale when overloaded past $M > 1$, and yields concrete model-independent falsification thresholds ($Z_1 = q_{\mathrm{eff}}/e_{\mathrm{EM}}$ and $\varepsilon$) for JUNO, LZ/XENONnT, paleo-detectors, and Windchime-class accelerometer arrays. Appendix A provides a self-contained, zero-dependency Python verification script executing all 11 numerical checks in strict isolated mode (`python -I -W error`).

---

## 1. Introduction and Prior Literature

Each theoretical ingredient builds on established physics literature:
- **Finite $S^1 \times S^2$ York-weighted Euclidean gravity and wormhole Stieltjes positivity:** Liu, Santos & Wiseman (2024, `arXiv:2402.04308`) and Herderschee & Remmen (`arXiv:2612.02568`).
- **Regular de Sitter cores, Born–Infeld field ceilings, and inner-horizon mass inflation:** Bardeen (1968), Born & Infeld (1934), Frolov, Markov & Mukhanov (1990), Poisson & Israel (1990), Ori (1991), Hayward (2006), and Carballo-Rubio, Di Filippo, Liberati, Pacilio & Visser (2022).
- **Dark-sector long-range $U(1)_D$ plasma, superheavy monopole cosmology, and charged PBH accretion:** Ackerman, Buckley, Carroll & Kamionkowski (2009), Heikinheimo et al. (2015), Agrawal et al. (2017), Chung, Kolb & Riotto (1998), and Bai & Orlofsky (2020).

**Original contributions of this study:** We execute the complete end-to-end finite-patch bound-finding pipeline—260-digit centered Stieltjes $LDL^T$ certification with one-loop prefactor perturbations, self-certified boundary kink ceilings $M_{\mathrm{kink}}(\theta)$, continuum-normalized Wick-rotated wall Hessian Cholesky certification on both convex and reflex-corner saddles, positive-$\Lambda$ Ultracold Nariai and Super-Nariai shielding, York stiffness and large-$D$ / Born–Infeld limiting analyses, exact 4D $(\beta, g_1)$ pinch-off mapping, and bottom-up $r = 0$ ODE/BVP core selection—and map the surviving sub-extremal sharp phase-melting core directly onto astrophysical dark-matter, collective dark-plasma, relic-production, dynamical black-hole, and underground laboratory tests, while documenting scope boundaries and excluded extensions transparently in Section 6.

---

## 2. Finite-Patch Euclidean Gravity and Wormhole Positivity

### 2.1 Boundary Action and Wall Embedding ODEs
Normalize lengths to the unit-charge cold extremal magnetic scale $r_0 \equiv \frac{\sqrt{\pi}}{e\,M_{\mathrm{Pl}}} = \frac{\sqrt{\pi}}{e}\ell_{\mathrm{Pl}} \equiv 1$, with $P_0 \equiv \frac{r_0^2}{2G} = \frac{\pi}{2e^2} = \frac{1}{8\alpha}$ and $P_w(\lambda) \equiv R_w(\lambda)^2 P_0$. On a finite observer cavity wall $W_\theta \simeq S^1 \times S^2$ with period $\beta$, York exponent $p = \frac{1}{3}$, and piecewise-linear curvature modulation $g(u) = \bar{g} + g_1(1 - 4u/\beta)$ (default $\beta = 3.1, g_1 = 1.0, \bar{g} = 0, w_\eta = 5.5$) pinned to $r(0) = r(\beta/2) = R_w(\lambda)$ ($\lambda R_w^4 - R_w^2 + 1 = 0$):
$$Z\big[W_\theta^{\sqcup n}\big] = \int_{\partial\mathcal{M} = W_\theta^{\sqcup n}} \mathcal{D}g\,\mathcal{D}A\,\mathcal{D}\psi\;e^{-I_E/\hbar},$$
$$I_E = -\frac{1}{16\pi G}\int_{\mathcal{M}}\sqrt{g}\,(R - 2\Lambda) + \int_{\mathcal{M}}\sqrt{g}\,\mathcal{L}_E^{\mathrm{mat}} - \frac{1}{8\pi G}\int_{W_\theta}\sqrt{h}\!\left(K - \frac{2p}{2p-1}\mathcal{G}(u)\right) - \frac{1}{8\pi G}\sum_{j=1}^2\int_{\sigma_j}\sqrt{\gamma}\,\Theta_j.$$
For a static exterior $f(r) = 1 - \frac{2M}{r} + \frac{q^2}{r^2} - \frac{\lambda}{3}r^2$, the ket wall embeds via:
$$\tau'(u) = \frac{r\cos\alpha}{\sqrt{f}}, \qquad r'(u) = r\sqrt{f}\sin\alpha, \qquad \alpha'(u) = \left(2\sqrt{f} + \frac{r f'}{2\sqrt{f}}\right)\cos\alpha - \left(\frac{r}{R_w}\right)^{1-6p}g(u),$$
with exterior joint angles $\Theta_1 = -2\alpha_0$, $\Theta_2 = 2\alpha(\beta/2)$, and Komar-reduced action:
$$\frac{I_{\mathrm{sol}}}{P_w} = \frac{2}{R_w^2}\int_0^{\beta/2} m_T(r)\tau'\,du - \frac{2(1-6p)}{3(1-2p)}\int_0^{\beta/2}\left(\frac{r}{R_w}\right)^{3-6p}g(u)\,du - (\Theta_1 + \Theta_2) - w_\eta\,\mathbf{1}_{q\neq 0},$$
where $m_T(r) = M - \frac{q^2}{r} - \frac{\lambda}{3}r^3$. At the default flat cap ($M = q = \lambda = 0$), shooting yields $\Theta_1 = 1.78017$, $\Theta_2 = 2.82978$, and $I_{\mathrm{cap}}/P_w = -4.58799$.

### 2.2 Gauss–Bonnet Cancellation, Stieltjes Positivity Crash, and One-Loop Prefactor Invariance
On $n$-boundary connected wormholes $\Sigma_n \times S^2(R_w)$ ($\mathcal{K}_\Sigma = 2\lambda - R_w^{-2} < 0$), 2D Gauss–Bonnet gives:
$$\frac{I_n^{\mathrm{wh}}(\lambda)}{P_w} = 2\pi(n-2) + \frac{2n\beta\bar{g}}{3(1-2p)} - n w_\eta \implies I_2 + I_4 \equiv 2 I_3.$$
Hilbert-space unitarity requires centered Stieltjes Hankel Gram matrices of $Y = \hat{O}_\eta - \kappa_1$ with $\kappa_n = N_n e^{-I_n}$ to be positive semidefinite:
$$C^{(0)}_{ab} = \mathbb{E}[Y^{a+b}] \succeq 0, \qquad M^{(1)}_{ab} = \kappa_1 C^{(0)}_{ab} + \mathbb{E}[Y^{a+b+1}] = L D L^T \succeq 0 \quad (D_k \ge 0).$$
For pure 4D Einstein–Maxwell ($I_{\mathrm{cap}}/P = -4.5880$, $I_2/P = -11.0$), $2I_{\mathrm{cap}} - I_2 = +1.8240\,P > 0 \implies D_1 < 0$ (negative quantum norm). Restoring positivity requires a horizonless unit-charge core ($|q| = 1$) satisfying $2I_{\mathrm{knot}} - I_2 < 0$ and the Null Energy Condition floor $S(r_c) = 3M - 2q^2/r_c \ge 0$ (which excludes horizonless $|q| \ge 2$ cores).

- **260-Digit One-Loop Prefactor Invariance at $P = 25$ and $P_0 = 17.13$ (Check 1):** Replacing tree-level $N_n = 1$ with both the canonical one-loop scaling $N_n = (2\pi P)^{1 - n/2}$ and $\mathcal{O}(10)$ perturbations that explicitly break $N_2 N_4 = N_3^2$ by factors of $0.01\times$ to $100\times$ (including worst-case all-5 adversarial multipliers) leaves every Sylvester sign invariant at **both** $P = 25$ and the Section 5.1 electromagnetic benchmark coupling $P_0 = \frac{1}{8\alpha_{\mathrm{EM}}} = 17.13$: pure Einstein–Maxwell remains indefinite ($C^{(0)} = [+,+,+]$, $M^{(1)} = [+,-,+]$) and the unit-charge monopole remains strictly positive definite ($C^{(0)} = M^{(1)} = [+,+,+]$). Structurally, $|2I_1 - I_2|P \gtrsim 31.2 \gg \ln 10$ already at $P_0 = 17.13$ ($\gtrsim 45.6$ at $P = 25$), while the non-Gaussian cumulant correction $(\kappa_2\kappa_4 - \kappa_3^2)/\kappa_2^3 \sim e^{-4\pi P} \lesssim e^{-215}$ is doubly exponentially suppressed relative to the Gaussian $2\kappa_2^3$ term in $\det C^{(0)}$.

---

## 3. Saddle Mode Stability, Positive Cosmological Constant, and Limiting Regimes

1. **Self-Certified Kink-Convexity Ceiling ($M_{\mathrm{kink}}$):** Requiring convex exterior joints $\Theta_1, \Theta_2 \ge 0$ ($r(u) \le R_w$) reduces to the exact 1D root $r(\beta/2; \alpha_0 = 0, M_{\mathrm{kink}}) = R_w(\lambda)$, giving $M_{\mathrm{kink}} = \mathbf{0.96723578}$ at $(3.1, 1.0, \lambda = 0)$ alongside strict continuum-normalized Wick-rotated wall Hessian Cholesky positivity $-H_{\mathrm{face}} / \Delta u \succ 0$.
2. **Ultracold Nariai Floor and Super-Nariai Cosmic Shielding ($\Lambda > 0$):** Real sub-Nariai throats exist iff $\lambda = \Lambda r_0^2 \le \frac{1}{4} \Longleftrightarrow \alpha > \Lambda / M_{\mathrm{Pl}}^2$. For $\lambda > \frac{1}{4}$, $\frac{d}{dr}(rf) \le 1 - 2\sqrt{\lambda} < 0$ forbids inner horizons and hourglass bounces, and constrained hyperbolic collars ($\mathcal{A}_{\min} \approx 1.9781$) lose their positivity violation above $\lambda_{\mathrm{crit}} \approx 0.7820$.
3. **York Stiffness Limit ($p \to \tfrac{1}{2}$ and $p = 500$):** Zero-mean profiles cancel the $1/(1-2p)$ pole smoothly via L'Hôpital's rule, and BVP collocation up to $p = 500$ confirms rigid Dirichlet convergence ($\max|r - 1| = O(1/p)$) with the pure-Einstein–Maxwell positivity crash intact (`+1.60 P`).
4. **Higher Dimensions ($D = 4 \to 100 \to \infty$) and $D = 9$ Convex-Corner Pinch-Off:** Rescaling $\beta_D = \frac{2\beta_{4\mathrm{D}}}{D-2}$, $g_{1,D} = \frac{D-2}{2}g_{1,4\mathrm{D}}$ maps $D$-dimensional caps onto 4D caps at $p_{\mathrm{eff}}(D) = \frac{D}{6(D-2)} \to \frac{1}{6}$, while $M_{\mathrm{kink}}(D)$ drops below $M_{\mathrm{NEC}}(D)$ at **$D = 9$**. *Just like the 4D $(\beta, g_1)$ pinch-off analyzed in Section 4.2, this $D = 9$ pinch-off closes only the strictly convex-corner cut ($\Theta_1 \ge 0$), not necessarily mode-stable reflex-corner monopole saddles ($\Theta_1 < 0$).*
5. **Born–Infeld UV Ceiling and Point-Geon Collapse:** Bounding radial magnetic energy via $m'(r) = \mathcal{E}_{\mathrm{BI}}(r) = \frac{b}{\sqrt{b^2 r^4 + 1} + b r^2}$ gives finite point self-mass $M_{\mathrm{self}}(b) = \frac{\Gamma(1/4)^2}{6\sqrt{\pi}}\sqrt{b}$ and throat radius $R_{\mathrm{wh}}(b) = \sqrt{1 - 1/(4b^2)}$ (terminating at $b \le \frac{1}{2}$). For every $b > \frac{1}{2}$, $f_{\mathrm{point}}(0) = 1 - 2b < 0$ and $M_{\mathrm{self}}(b) > M_{\mathrm{ext,EBI}}(b)$: regulating the $r = 0$ field alone still collapses behind a horizon unless the total core mass is strictly sub-extremal ($M < M_{\mathrm{ext}}$).

---

## 4. Boundary Parameter Space, Reflex-Corner Stability, and Regular Core Selection

### 4.1 Convex-Kink Pinch-Off Boundary and Gentle-Wall Mass Band
An earlier multi-wall intersection across $\Theta_{16}$ produced a narrow `0.47%` interval `[0.8168, 0.8245]` matching the exact width (`0.0077`) of the steepest grid corner $(\beta = 3.5, g_1 = 2.2)$. Mapping the exact 4D convex-kink pinch-off curve $M_{\mathrm{kink}}(\beta, g_{1,\mathrm{pinch}}) = M_{\mathrm{NEC}}(\beta, g_{1,\mathrm{pinch}})$ demonstrates that this narrow interval was a **grid-cutoff artifact**:

| Wall Period $\beta$ | Pinch-Off Steepness $g_{1,\mathrm{pinch}}(\beta)$ | Pinch-Off Mass $M_{\mathrm{pinch}}$ | Pure-EM Crash $2I_{\mathrm{cap}} - I_2$ at Pinch |
| :---: | :---: | :---: | :---: |
| `2.2` | `2.8655` | `0.7520` | `+3.746 P` |
| `2.6` | `2.6603` | `0.7737` | `+2.905 P` |
| `3.1` | `2.4194` | `0.7990` | `+2.034 P` |
| `3.5` | **`2.2428`** *(0.043 past 2.20)* | `0.8171` | `+1.457 P` |
| `4.0` | `2.0437` | `0.8371` | `+0.863 P` |
| `4.5` | `1.8677` | `0.8542` | `+0.383 P` |

- Stepping to $(3.5, 2.5)$ drives $M_{\mathrm{kink}} - M_{\mathrm{NEC}} = -0.0503 < 0$ while the pure-EM wormhole still crashes (`+1.521 P`), shutting the **strictly convex-corner** ($\Theta_1 \ge 0$, $r(u) \le R_w$) window.
- Along gentle convex walls ($g_1 = 1.0, w_\eta = 5.5$), the pure-EM positivity crash turns off at $\beta_{\mathrm{crash,max}} = \mathbf{4.7521}$, yielding the **grid-independent gentle convex-wall band** $\hat{M} \in [0.8527,\, 0.9573]$.

### 4.2 Continuum-Normalized Wall Hessian Stability of Reflex-Corner Saddles
To test whether the steep-wall pinch-off at $(\beta = 3.5, g_1 = 2.5)$ ($M_{\mathrm{kink}} = 0.7690 < M_{\mathrm{NEC}} = 0.8193$) eliminates physical monopole saddles or only the geometric cut $\Theta_1 \ge 0$, we evaluate the exact first-order off-shell conformal wall action $I_{\mathrm{off}}[r(u)]$ and its continuum-normalized ($L^2$ Sturm–Liouville) Wick-rotated tridiagonal Hessian $-H_{\mathrm{face}} / \Delta u = -\frac{1}{\Delta u}\nabla^2 I_{\mathrm{off}}[r_{\mathrm{cl}}]$ along the reflex-corner branch ($\Theta_1 < 0$, wall bulging outside $R_w$ by `0.3%–1.2%`) across $M \in [0.85, 0.98]$:

| Mass $M$ | Joint $\Theta_1$ | Max Wall $r_{\max}$ | NEC $\sigma$ | $2I_{\mathrm{knot}} - I_2$ | $\lambda_{\min}(-H_{\mathrm{face}}/\Delta u)$ | Cholesky PD | $d\beta_{\mathrm{sol}}/dM$ | Stieltjes $M^{(1)}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.85` | `-0.2553` | `1.0027` | `+0.1704` | **`-6.8162 P`** | **`+31.90`** | **Yes** | `+23.7` | `[+, +, +]` |
| `0.88` | `-0.3700` | `1.0050` | `+0.3337` | **`-6.1797 P`** | **`+35.63`** | **Yes** | `+32.3` | `[+, +, +]` |
| `0.90` | `-0.4557` | `1.0068` | `+0.4411` | **`-5.6925 P`** | **`+39.02`** | **Yes** | `+41.7` | `[+, +, +]` |
| `0.92` | `-0.5514` | `1.0087` | `+0.5477` | **`-5.1377 P`** | **`+43.63`** | **Yes** | `+57.2` | `[+, +, +]` |
| `0.95` | `-0.7237` | `1.0113` | `+0.7067` | **`-4.1171 P`** | **`+55.21`** | **Yes** | `+112.0` | `[+, +, +]` |
| `0.98` | `-0.9676` | `1.0120` | `+0.8684` | **`-2.6393 P`** | **`+87.38`** | **Yes** | `+427.1` | `[+, +, +]` |

- **Result and Grid Convergence:** Dividing by grid spacing $\Delta u = \frac{\beta/2}{n_{\mathrm{grid}} - 1}$ removes the $\mathcal{O}(\Delta u)$ discretization scaling of the raw finite-difference matrix; refining $n_{\mathrm{grid}} = 51 \to 101$ at $M = 0.90$ confirms continuum convergence (`39.0236` vs. `39.0080`, `0.04%` relative difference; Check 3). Every reflex-corner monopole saddle across $M \in [0.85, 0.98]$ is **strictly mode-stable** under $-H_{\mathrm{face}} / \Delta u \succ 0$ (Cholesky certified, $\lambda_{\min} = +31.90 \to +87.38$), **canonically convex** ($d\beta_{\mathrm{sol}}/dM > 0$), **NEC-positive**, and **rescues Stieltjes positivity** ($2I_{\mathrm{knot}} - I_2 \in [-6.82, -2.64]\,P < 0$, $C^{(0)} = M^{(1)} = [+,+,+]$).
- **Mode-Stability Scope Caveat:** Explicitly, $-H_{\mathrm{face}} / \Delta u$ certifies **1D spherically symmetric radial-wall (conformal) modes at fixed bulk Reissner–Nordström geometry and fixed joints ($\delta r(0) = \delta r(\beta/2) = 0$)**, not $\ell \ge 2$ angular ripples on $S^2$ or coupled bulk graviton/gauge fluctuations.
- **Consequence:** Within this radial-wall minisuperspace sector, the steep-wall pinch-off $M_{\mathrm{kink}} < M_{\mathrm{NEC}}$ closes **only** the geometric boundary-convexity restriction $\Theta_1 \ge 0$ ($r(u) \le R_w$), not the space of mode-stable horizonless monopole saddles. Retaining mode-stable reflex corners removes the pinch-off altogether and opens the sub-extremal horizonless mass band smoothly up to the extremal horizon ceiling $\hat{M} \in [0.85,\, 1.0)$ (containing the convex gentle-wall subset $[0.8527, 0.9573]$).

### 4.3 Regular $r = 0$ Core Selection
Across the sub-extremal band $\hat{M} \in [0.85, 1.0)$, integrating regular $r = 0$ core models outward cleanly separates sharp cores from boundary-violating configurations on $R_w = 1$ (and for $r_{\max} \approx 1.012 > 1$ on reflex walls, Maxwell accuracy improves further):
- **Excluded configurations:** Fuzzy $k = 1$ phase-melting core (`> 25%` wall deviation $> 1\%$), gravitating `SU(2)` 't Hooft–Polyakov BVP (`89.6%` non-Abelian hair leak whenever horizonless), and unconfined TOV Fermi gas ($f'(r) = 2(Mr - 1)/r^3 < 0$ inside $(0, 1]$).
- **Selected regular core (`sharp_phase_melting_knot_k12`):** Nonlinear-electrodynamics phase-melting core from the covariant action $S = \int d^4x\sqrt{-g}[\frac{c^3}{16\pi G}(R - 2\Lambda) - \mathcal{L}(\mathcal{F})]$:
  $$G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}\Big(\mathcal{L}_{\mathcal{F}}F_{\mu\alpha}F_\nu{}^\alpha - g_{\mu\nu}\mathcal{L}(\mathcal{F})\Big), \qquad \rho_m(r) = \frac{\rho_{\mathrm{melt}}}{\big[1 + (r/a)^{2k}\big]^{2/k}}\quad (k = 12),$$
  satisfying WEC and NEC everywhere, `< 0.1%` Maxwell deviation on $R_w = 1$, and a smooth de Sitter center $f(r) \to 1 - (\Lambda_{\mathrm{melt}}/3)r^2$ as $r \to 0$.

---

## 5. Superheavy Dark-Sector Phenomenology and Underground Detection

### 5.1 Sub-Extremal Mass Band and Force-to-Gravity Ratio
Coupling the $k = 12$ phase-melting core to a hidden dark $U(1)_D$ gauge field ($e_D$) sets $M_{\mathrm{core}} = \hat{M}\frac{\sqrt{\pi}}{e_D}M_{\mathrm{Pl}}$ and $R_{\mathrm{core}} = \hat{a}\frac{\sqrt{\pi}}{e_D}\ell_{\mathrm{Pl}}$.
- **Fixed Force-to-Gravity Ratio:** Because Heaviside–Lorentz magnetic charge $g_D = 2\pi / e_D$ (or dual electric charge $q_D = g_D$) and $M_{\mathrm{core}} \propto 1/e_D$ scale identically,
  $$\frac{F_{\mathrm{dark}}}{F_{\mathrm{grav}}} = \frac{1}{\hat{M}^2} \in [1.091,\, 1.375]\quad \big(\text{convex band } [0.8527, 0.9573];\; (1.0,\, 1.38] \text{ with mode-stable reflex corners}\big).$$
- **Astrophysical Constraints and Mass Scale:** Two-body transfer scattering ($\sigma_T / M \le 1.8 \times 10^{-15}\,\mathrm{cm^2/g} \ll 1\,\mathrm{cm^2/g}$), microlensing ($< 10^{22}\text{ g}$), post-inflation Kibble avoidance ($\Lambda_{\mathrm{melt}} \ge 1.6 \times 10^{16}\text{ GeV} \Rightarrow M < 4.5\text{ g}$), and Standard-Model-like dark coupling $e_D \in [e_{\mathrm{EM}}, e_s]$ place the $e_D = e_{\mathrm{EM}} = 0.302822$ benchmark ($P_0 = \frac{1}{8\alpha_{\mathrm{EM}}} = 17.13$) at:
  $$M_{\mathrm{core}}(e_{\mathrm{EM}}) = \mathbf{108.6\text{ to } 121.9\,\mu\text{g}} \qquad \big(\text{extending to } M_{\mathrm{ext}} = 127.39\,\mu\text{g} \approx 127.4\,\mu\text{g} \text{ as } \hat{M} \to 1^-\big).$$

### 5.2 Charge Neutrality, Collective Dark-Plasma Stability, and Dual Dark-Electric Screening
- **Charge-Neutrality Requirement:** Because $F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1/\hat{M}^2 > 1$, macroscopic galactic halos must maintain 50/50 charge neutrality ($n_+ = n_-$, $|n_+ - n_-|/(n_+ + n_-) \ll 1$); otherwise uncompensated long-range dark repulsion exceeds gravity and unbinds halos.
- **Coupling-Independent Plasma Frequency (Heaviside–Lorentz Units):** With Heaviside–Lorentz charge $g_D = 2\pi / e_D$, a 50/50 neutral $+ / -$ dark plasma supports collective oscillations at
  $$\omega_p = \sqrt{\frac{n_{\mathrm{DM}} g_D^2}{M_{\mathrm{core}}}} = \sqrt{\frac{4\pi G\,\rho_{\mathrm{DM}}}{\hat{M}^2}} = \frac{1}{\hat{M}}\,\omega_{\mathrm{Jeans}} \qquad (\text{independent of } e_D \text{ and } M_{\mathrm{core}}).$$
- **Bullet Cluster Two-Stream and Weibel Bounds:** Solving the symmetric warm-beam fluid dispersion relation $\frac{\omega_p^2/2}{(\omega - k v_0)^2 - k^2\sigma_v^2} + \frac{\omega_p^2/2}{(\omega + k v_0)^2 - k^2\sigma_v^2} = 1$ at Bullet Cluster kinematics ($v_{\mathrm{rel}} = 4{,}000\text{ km/s} \Rightarrow v_0 = 2{,}000\text{ km/s}$, $\sigma_v = 1{,}000\text{ km/s} \Rightarrow \sigma_v / v_0 = 0.5$) yields $\max_k(\Gamma/\omega_p) = 0.3170$ (vs. cold $0.3536$):
  - **Bullet Cluster Core** ($0.3\text{ Mpc}$, $\rho = 10^{-24}\text{ g/cm}^3$, $t_{\mathrm{cross}} = 73.3\text{ Myr}$): warm two-stream = **`0.82` e-folds** (`< 1` e-fold, well below the `10–20` e-folds required for nonlinear drag); transverse Weibel = **`0.034` e-folds**.
  - **Bullet Cluster Average** ($1.0\text{ Mpc}$, $\rho = 10^{-25}\text{ g/cm}^3$, $t_{\mathrm{cross}} = 244\text{ Myr}$): warm two-stream = **`0.86` e-folds**; Weibel = **`0.036` e-folds**.
  - *Landau-damping conservatism:* Full kinetic Vlasov–Poisson Landau damping at thermal velocity ratio $\sigma_v / v_0 = 0.5$ suppresses collective growth further, making the warm-fluid `0.82` e-fold upper bound conservative.
- **Long-Time Cold-Stream Screening, Electric–Magnetic Duality, and Strong-Coupling Caveat:** Equilibrium Maxwellian halos are Landau-stable, while multi-Gyr cold subhalo streams could accumulate $\mathcal{O}(5\text{–}15)$ e-folds if $m_{\gamma_D} \equiv 0$. Introducing an ultra-light dark-photon mass $m_{\gamma_D} = 10^{-25}\text{ eV}$ gives a screening range $\lambda_{\mathrm{screen}} = \hbar c / m_{\gamma_D} = \mathbf{63.95\text{ pc} \approx 64\text{ pc}}$ (eliminating kpc-scale tidal-stream plasma modes) while maintaining $m_{\gamma_D} R_w = \mathbf{4.8 \times 10^{-53}} \approx 0$ on the Planck-scale cavity wall.
  - **Abelian–Higgs Flux-Tube & Strong-Coupling Caveats:** For *magnetic* monopoles, a Higgs/Meissner dark-photon mass confines magnetic flux into Abrikosov–Nielsen–Olesen (ANO) flux tubes binding $+g_D/-g_D$ pairs rather than producing free Yukawa screening. Switching to the **electric–magnetic dual dark-electric core** ($B_D \leftrightarrow E_D$, whose classical Maxwell stress-energy tensor $T_{\mu\nu}$ and finite-patch bounds are identical) avoids confining magnetic flux tubes, but preserving $M \in [108.6, 127.4]\,\mu\text{g}$ fixes the dual electric charge at $q_D = g_D = 2\pi / e_{\mathrm{EM}} \approx 68.5\,e_{\mathrm{EM}}$, corresponding to $\alpha_D^{\mathrm{dual}} = q_D^2/(4\pi) = 1/(4\alpha_{\mathrm{EM}}) \approx \mathbf{34.3} \gg 1$—placing perturbative $m_{\gamma_D} = 10^{-25}\text{ eV}$ Higgs/Stueckelberg screening in a **strongly coupled (non-perturbative)** regime. By contrast, retaining the weakly coupled magnetic monopole ($e_D = e_{\mathrm{EM}}$, $\alpha_D = \alpha_{\mathrm{EM}} \approx 1/137$) with massless $m_{\gamma_D} = 0$ avoids strong coupling completely.

### 5.3 Cosmological Relic-Abundance Channels and Sparse PBH Accretion
Because $\Lambda_{\mathrm{melt}} > V_{\mathrm{inf,max}}^{1/4} = 1.6 \times 10^{16}\text{ GeV}$ prevents post-inflation Kibble overclosure, we evaluate three production channels for $\Omega_{\mathrm{DM}} h^2 = 0.120$ at $M_{\mathrm{core}} \approx 109\text{–}122\,\mu\text{g}$ ($\sim 6.1\text{–}6.8 \times 10^{19}\text{ GeV}$):
1. **Adiabatic Inflationary Gravitational Production (Chung–Kolb–Riotto) — Ruled Out:** Planck/BICEP ($r < 0.036$) bounds $H_{\mathrm{inf}} \le 4.8\times 10^{13}\text{–}6.1 \times 10^{13}\text{ GeV}$, giving $M_{\mathrm{core}} / H_{\mathrm{inf}} \gtrsim 10^6 \implies e^{-\pi M/H} \approx 0$.
2. **Late-Inflation Kibble Dilution — Viable (Timing-Sensitive):** Symmetry breaking occurring $N_{\mathrm{rem}} \approx 21.8$ e-folds before inflation ends (within 50–60 total e-folds) dilutes cores to $\Omega_{\mathrm{DM}} h^2 = 0.120$ with automatic 50/50 charge neutrality, though requiring tuned transition timing.
3. **Evaporated Ultralight PBH Remnants via Sparse Poisson Accretion — Conditional (Coupled to Channel 2):** Ultralight PBHs ($M_{\mathrm{PBH}} \in [1,\,10^8]\text{ g}$) evaporate in $\tau_{\mathrm{evap}} \approx 4\times 10^{-28}(M_{\mathrm{PBH}}/\text{g})^3\,\text{s} \in [4\times 10^{-28},\,4\times 10^{-4}]\text{ s} \ll 1\text{ s}$ (prior to BBN), matching $\Omega_{\mathrm{DM}} h^2 = 0.120$ for $\beta_{\mathrm{PBH}} \in [10^{-21},\,10^{-9}]$.
   - **Charging Mechanism, Ambient-Bath Coupling, and Multi-Charge Refinement:** An initially neutral PBH cannot spontaneously emit superheavy dark monopoles via Hawking radiation and evaporates completely unless charged. Neutral PBHs halt at stable $|q_D| = 1$ remnants only if they accrete pre-existing dark monopoles from a trace primordial bath, acquiring net dark charge $Q_D \sim \pm\sqrt{N_{\mathrm{acc}}}$ via random Poisson fluctuations (Bai & Orlofsky 2020)—which automatically yields the 50/50 charge neutrality required in Section 5.2. *Origin and overclosure constraint:* Because post-inflation Kibble production and adiabatic gravitational production (Channel 1) are closed, this trace primordial monopole bath must itself originate from a sub-dominant **Channel 2** (late-inflation Kibble dilution) population, requiring the un-accreted ambient bath to remain below $\Omega_{\mathrm{DM}} h^2 = 0.120$ while still supplying $N_{\mathrm{acc}} \sim \mathcal{O}(1)$ captures per PBH (a non-trivial constraint without additional dark-monopole annihilation or late entropy dilution). *Sparse-accretion and multi-charge caveat:* Poisson $\sqrt{N}$ accretion lands predominantly on unit-charge $|q_D| = 1$ horizonless remnants only in the sparse-accretion regime ($N_{\mathrm{acc}} \sim \mathcal{O}(1)$); larger $N_{\mathrm{acc}} \gg 1$ leaves multi-charge remnants $|Q_D| \sim \sqrt{N_{\mathrm{acc}}} \ge 2$, which are **not** excluded by the Section 2.2 NEC floor (that floor constrains only horizonless cores) and instead remain extremal Reissner–Nordström black holes ($F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1$) rather than horizonless $k = 12$ cores.

### 5.4 Dynamical Inner-Horizon Mass Inflation: Effective UV-Cutoff Timescale
Overloading the $k = 12$ phase-melting core past $M > 1$ forms an outer horizon $r_+$ and inner bounce horizon $r_-$ with positive blueshift surface gravity $\kappa_- > 0$. Perturbing a **10-solar-mass black hole** ($r_+ = 27.6\text{ km}, r_- = 1.98\text{ km}, Q/M = 0.5$) with a tiny infalling Price wave ($L_{\mathrm{in}} \propto \varepsilon v^{-12}$, $\varepsilon = 10^{-12}$) and evaluating uncapped Poisson–Israel advanced-time growth truncated at the gentle-wall midpoint core melting ceiling ($\hat{a}_{12} = c_{12} / \hat{M}_{\mathrm{mid}} = 0.73105$, $K_{\mathrm{melt}} = 4.08 \times 10^{129}\text{ cm}^{-4}$) exceeds nuclear-dissociation tidal curvature ($K = 10^{52}\text{ cm}^{-4}$) at **`0.110 ms`** and reaches $K_{\mathrm{melt}}$ at an **effective UV-cutoff saturation timescale of `0.201 ms`**:
- The `0.201 ms` figure represents the advanced-time scale at which perturbative Poisson–Israel blueshift reaches the nonlinear-electrodynamics curvature scale $K_{\mathrm{melt}}$, not a full nonlinear backreacted GR dynamical evolution of the inner horizon (cf. Ori contraction and Carballo-Rubio et al. 2022).
- Within this semiclassical estimate, infalling macroscopic matter is destroyed at the inner-horizon curvature wall within `0.20 ms`, well before any Planckian bounce.

### 5.5 Underground Laboratory Target Card
For $M \in [108.6,\, 127.4]\,\mu\text{g}$ ($e_D = e_{\mathrm{EM}}$, dynamically capped at $M_{\mathrm{ext}} = 127.39\,\mu\text{g}$) at canonical local density $\rho_{\mathrm{DM}} = 0.30\,\mathrm{GeV/cm^3} = 5.348 \times 10^{-25}\,\mathrm{g/cm^3}$, $v_0 = 220\text{ km/s}$, and Earth-frame mean speed $\langle v \rangle = 260\text{ km/s}$ ($\beta = 8.67\times 10^{-4}$, midpoint of `250–270 km/s`):
- **Local Kinematics and Earth Transparency:** $n = \rho_{\mathrm{DM}}/M \in [4.20,\, 4.92]\times 10^{-21}\,\mathrm{cm^{-3}}$, mean inter-core spacing $n^{-1/3} = \mathbf{58.8\text{–}62.0\text{ km}}$ (`60.4 km` midpoint), isotropic crossing flux $\Phi = n\langle v\rangle \in \mathbf{[0.0344,\, 0.0404]\,\mathrm{m^{-2}\,yr^{-1}}}$ (`0.0291–0.0342` at $v_0 = 220\text{ km/s}$). Because $E_{\mathrm{kin}} = \frac{1}{2}Mv^2 \approx 3{,}670\text{–}4{,}310\text{ J} \approx 2.5\times 10^{16}\text{ MeV}$, crossing the full Earth diameter even at $Z_1 = 1$ dissipates `< 3 × 10^-5` of kinetic energy (full $4\pi$ Earth transparency).
- **Low-Velocity Stopping Power ($v / v_{\mathrm{Bohr}} = 0.119 \ll 1$; High-Speed Bethe–Bloch Inapplicable):**
  - **Branch A (Model-Independent Effective Visible Millicharge $Z_1 \equiv q_{\mathrm{eff}} / e_{\mathrm{EM}}$):** Low-velocity Lindhard–Scharff electronic stopping $S_e = 8\pi e^2 a_0 \frac{Z_1^2 Z_2}{(Z_1^{2/3}+Z_2^{2/3})^{3/2}}\frac{v}{v_{\mathrm{Bohr}}}$ plus screened Thomas–Fermi nuclear elastic stopping (smooth ZBL $\leftrightarrow$ quantum Born crossover), yielding at $Z_1 = 10^{-4}$: CH2 `(2.51e-6 elec + 4.51e-6 nuc) MeV/cm`, LXe `(3.03e-7 elec + 8.42e-6 nuc) MeV/cm`, Mica `(2.04e-6 elec + 1.21e-5 nuc) MeV/cm` (scaling $\propto Z_1^2$). Expressing Branch A directly in terms of $Z_1$ accommodates two distinct UV portals cleanly:
    - *Portal A1 — Weakly coupled magnetic monopole ($e_D = e_{\mathrm{EM}}$, $\alpha_D = \alpha_{\mathrm{EM}}$) + Witten-effect $\theta$-portal:* Coupling via $\mathcal{L}_\theta = \frac{\theta\,e_{\mathrm{EM}} e_D}{16\pi^2}\big(F_{\mu\nu}\tilde{F}_D^{\mu\nu} + F_{D\mu\nu}\tilde{F}^{\mu\nu}\big) = \frac{\theta\,e_{\mathrm{EM}} e_D}{8\pi^2}F_{\mu\nu}\tilde{F}_D^{\mu\nu}$ induces an electric millicharge $Z_1 = \theta / (2\pi)$ directly on the unit magnetic monopole ($g_D = 2\pi / e_D$), avoiding both observable Dirac strings and strong dark coupling completely.
    - *Portal A2 — Dual dark-electric core + kinetic mixing:* Preserving $M \in [108.6, 127.4]\,\mu\text{g}$ on the dual dark-electric branch fixes $q_D = g_D = 2\pi / e_{\mathrm{EM}} \approx 68.5\,e_{\mathrm{EM}}$, so kinetic mixing $\varepsilon_{\mathrm{kin}} F_{\mu\nu}F_D^{\mu\nu}$ produces $Z_1 = \varepsilon_{\mathrm{kin}} / (2\alpha_{\mathrm{EM}}) \approx 68.5\,\varepsilon_{\mathrm{kin}}$ (making $\varepsilon_{\mathrm{kin}}$ reach `68.5×` tighter than $Z_1$, while $\alpha_D^{\mathrm{dual}} = 1/(4\alpha_{\mathrm{EM}}) \approx 34.3$ places perturbative $10^{-25}\text{ eV}$ screening in a strongly coupled regime).
  - **Branch B (Massless Dark-Magnetic Core, $g_{\mathrm{eff}} = \varepsilon g_{\mathrm{Dirac}}$):** Low-velocity Ahlen–Kinoshita (1982) Fermi-gas electronic stopping $(dE/dx)_{\mathrm{AK}} = \frac{\pi n_e \varepsilon^2 (\hbar c)^2}{2 m_e c^2}\frac{\beta}{\beta_F}[\ln(2 k_F a_0) - \frac{1}{2}]$ plus gap-free nuclear magnetic-dipole elastic stopping on spin-nonzero nuclei ($^{1}\text{H}, ^{129/131}\text{Xe}, ^{27}\text{Al}, ^{39}\text{K}$), yielding at $\varepsilon = 10^{-4}$: CH2 `1.93e-7 AK_elec` (`6.26e-10 nuc_dip`), LXe `4.01e-7 AK_elec`, Mica `4.91e-7 AK_elec` (`5.06e-9 nuc_dip`) MeV/cm. *Insulator caveat:* Drell Zeeman level-crossing turns off for $\varepsilon < 0.1$, and insulator band gaps suppress magnetic electronic stopping below $\beta \sim 10^{-3}$, making Ahlen–Kinoshita an optimistic electronic upper bound. *Dirac-string quantization caveat:* Under pure kinetic mixing with a massless dark photon, a fractional visible magnetic charge $g_{\mathrm{eff}} = \varepsilon g_{\mathrm{Dirac}}$ violates Dirac charge quantization with ordinary electrons ($e_{\mathrm{EM}} g_{\mathrm{eff}} = 2\pi\varepsilon \notin 2\pi\mathbb{Z}$), rendering its Dirac string physically observable via Aharonov–Bohm scattering; a string-free visible portal instead requires magnetic/$\theta$-mixing, which maps directly onto **Branch A (Portal A1)**.
- **JUNO Optimistic Floor vs. Conservative Slow-Track Regime (Species-Split $\text{CH}_2$ Quenching):**
  - At $v = 260\text{ km/s}$, the maximum elastic energy transfer to a stationary electron is $2 m_e v^2 = \mathbf{0.77\text{ eV}}$ (below the `~3.5–4.5 eV` organic scintillator excitation gap), and JUNO's `~18,000` 20-inch PMTs (`~30 kHz` dark rate each) generate **`~49,000` random dark hits** (`> 40,000`) over a `90.8 μs` crossing—requiring `~10–50 MeV_ee` (`20 MeV_ee` benchmark) on a dedicated slow-track trigger.
  - Because maximum nuclear recoil energies at $260\text{ km/s}$ are `1.41 keV` on $^{1}\text{H}$ and `16.8 keV` on $^{12}\text{C}$ (with $^{12}\text{C}$ carrying `66.4%` of nuclear stopping in $\text{CH}_2$), we split Birks quenching by species: **$q_{\mathrm{nr}}(^{1}\text{H}) = 0.12$** and **$q_{\mathrm{nr}}(^{12}\text{C}) = 0.04$**.
  - We list **both** the `1.0 MeV_ee` (Lindhard–Scharff + species-split nuclear) **Optimistic floor (gap-free electronic + zero dark noise)** ($Z_{1,\min} = \mathbf{1.23 \times 10^{-3}}$) and the **Conservative (`20 MeV_ee`, nuclear-recoil only)** slow-track row using **only** gap-free species-split Birks-quenched nuclear recoils ($\sum_i q_{\mathrm{nr},i} (dE/dx)_{\mathrm{nuc},i} \ge 20\,\mathrm{MeV_{ee}} / 2{,}360\,\mathrm{cm} = 8.475\times 10^{-3}\,\mathrm{MeV_{ee}/cm}$), which gives exact conservative Branch A falsification down to $Z_{1,\min} = \mathbf{1.72 \times 10^{-2}}$ (`1.718 × 10^-2`; corresponding to $\theta \ge 0.108$ under Portal A1 or $\varepsilon_{\mathrm{kin}} \ge 2.51 \times 10^{-4}$ under Portal A2), while Branch B nuclear-dipole-only stopping is not reached for $\varepsilon \le 0.1$.
- **Detector Transit Rates and 90% CL Falsification Thresholds ($\ge 2.30$ expected transits in 5 yr live run or 500 Myr crystal):**

| Detector | $A_{\mathrm{proj}}$ | Rate ($\mathrm{yr}^{-1}$) | Expected Transits | Branch A $Z_{1,\min}$ ($q_{\mathrm{eff}}/e_{\mathrm{EM}}$) | Branch B $\varepsilon_{\min}$ (AK) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **JUNO Optimistic Floor** (`17.7 m` CH2, `1.0 MeV_ee`, 5 yr) | `984.2 m²` | `33.9–39.8` | **`170–199`** | **`1.23 × 10⁻³`** | **`4.69 × 10⁻³`** | **Optimistic floor** (gap-free elec + zero dark noise) |
| **JUNO Conservative** (`17.7 m` CH2, `20 MeV_ee`, 5 yr) | `984.2 m²` | `33.9–39.8` | **`170–199`** | **`1.72 × 10⁻²`** | *Not reached* (`ε ≤ 0.1`) | **Conservative 5-yr falsifier** (`q_H=0.12, q_C=0.04` nuc only; beats `~49k` PMT dark hits) |
| **LZ/XENONnT Inner TPC** (5 yr) | `1.7 m²` | `0.059–0.069` | `0.29–0.34` | *Flux-limited* (`7.4e-4` energy) | *Flux-limited* (`1.6e-3` energy) | `< 2.3` hits in 5 yr (needs `~36 yr` or XLZD) |
| **LZ Gd-LS Outer Det.** (5 yr) | `12.8 m²` | `0.44–0.52` | `2.20–2.59` | **`2.69 × 10⁻³`** (opt.) | **`1.02 × 10⁻²`** (opt.) | Clears `2.3` across convex `[108.6, 121.9] μg` |
| **LZ/XENONnT Water Veto** (5 yr) | `57.9 m²` | `1.99–2.34` | `10.0–11.7` | *Blind* | *Blind* | Zero Cherenkov light ($\beta = 8.7\times 10^{-4} \ll 0.75$) |
| **Paleo Mica (Classic Etch, 500 Myr)** | `50 cm²` (`100 cm² slab`) | `1.7–2.0 × 10⁻⁴` | `86k–101k` | *Not reached* (`Z_1 ≤ 0.1`) | *Not reached* (`ε ≤ 0.1`) | Bare core `dE/dx_nuc << 6,800 MeV/cm` etch gate |
| **Paleo Nano-Track (500 Myr)** | `50 cm²` (`100 cm² slab`) | `1.7–2.0 × 10⁻⁴` | `86k–101k` | **`9.55 × 10⁻³`** | *Not reached* (`ε ≤ 0.1`) | **Active Branch A falsifier** (`≥ 0.1 MeV/cm` nuc) |
| **Windchime `1 m³`** (`ε = 0`, 5 yr) | `1.5 m²` | `0.052–0.061` | `0.26–0.30` | `0` *(pure gravity)* | `0` *(pure gravity)* | Flux-limited at `1 m³`; needs `~3.0 m` cube & sub-SQL array |

*(Note on paleo geometry: a two-sided `100 cm²` flat crystal slab in an isotropic $4\pi$ flux has Cauchy mean projected area $\langle A_{\mathrm{proj}}\rangle = A/2 = 50\,\mathrm{cm}^2$, yielding `86k–101k` transits over `500 Myr`.)*

- **Windchime Pure-Gravity Impulse ($\varepsilon = 0$, $b = 1\text{ cm}$, $v = 260\text{ km/s}$):**
  $$\Delta v = \frac{2GM}{bv} = \mathbf{5.58\text{ to } 6.54 \times 10^{-19}\,\mathrm{cm/s}} \quad (\mathbf{5.58\text{ to } 6.54 \times 10^{-21}\,\mathrm{m/s}}), \qquad \tau_{\mathrm{flyby}} = \frac{b}{v} = \mathbf{38.5\text{ ns}},$$
  with peak acceleration $a_{\mathrm{peak}} = 7.25\text{–}8.50 \times 10^{-14}\,\mathrm{m/s^2}$ (requiring coherent multi-sensor sub-SQL array summation plus a `~3.0 m` cube for `>= 2.3` direct crossings in 5 yr).

---

## 6. Scope Boundaries, Excluded Extensions, and Open Problems

| Topic | Technical Status | Summary |
| :--- | :--- | :--- |
| **Steep-wall `0.8206 ± 0.47%` grid sliver & Hessian scope** | **Resolved (1D radial scope)** | `(3.5, 2.2)` sat `0.043` shy of $g_{1,\mathrm{pinch}}(3.5) = 2.2428$. Continuum-normalized $-H_{\mathrm{face}} / \Delta u$ Cholesky checks prove **reflex-corner saddles ($\Theta_1 < 0$) at `(3.5, 2.5)` are radial-wall mode-stable ($\lambda_{\min} = +31.9 \to +87.4$) and rescue Stieltjes positivity**, leaving the sub-extremal window open up to $\hat{M} < 1$ within fixed-bulk 1D radial-wall variations ($\ell \ge 2$ and coupled bulk graviton/gauge fluctuations remain open). |
| **One-loop prefactor sensitivity of Stieltjes crash** | **Certified invariant** | 260-digit checks at both $P = 25$ and benchmark $P_0 = 1/(8\alpha_{\mathrm{EM}}) = 17.13$ confirm canonical $N_n = (2\pi P)^{1-n/2}$ and $\mathcal{O}(10)$ perturbations breaking $N_2 N_4 = N_3^2$ by $0.01\times$–$100\times$ preserve `[+,-,+]` crash and `[+,+,+]` rescue. |
| **Branch A portal duality & strong-coupling caveat** | **Model-independent $Z_1$** | Branch A thresholds are reported in $Z_1 = q_{\mathrm{eff}}/e_{\mathrm{EM}}$, which maps to $\theta/(2\pi)$ on a weakly coupled magnetic monopole (Witten effect, avoiding strong coupling) or $\varepsilon_{\mathrm{kin}}/(2\alpha_{\mathrm{EM}}) \approx 68.5\,\varepsilon_{\mathrm{kin}}$ on a dual dark-electric core (where $\alpha_D^{\mathrm{dual}} \approx 34.3$ places perturbative $10^{-25}\text{ eV}$ `64 pc` screening in a strongly coupled regime). |
| **PBH sparse-accretion relic channel** | **Conditional on Channel 2** | Trace monopole bath required for $N_{\mathrm{acc}} \sim \mathcal{O}(1)$ PBH captures must come from sub-dominant Channel 2 without ambient overclosure; multi-charge $\lvert Q_D \rvert \ge 2$ remnants remain extremal RN black holes ($F_{\mathrm{dark}}/F_{\mathrm{grav}} = 1$). |
| **Proton-scale $SU(2)_L$ weak-force screening check** | **Excluded** | Evaluated Yukawa screening at the proton radius ($0.84\text{ fm}$) instead of the Planck cavity wall ($R_w \sim 10^{-19}\text{ fm}$), where $m_W R_w = 3.85\times 10^{-17} \ll 1$ is unscreened. |
| **Dirac Fermi-bag MIT proton model & `N_gen <= 3` checks** | **Decoupled** | At `105 μg` the Dirac Fermi-bag fails `N_F = 0.30 < 1`; at QCD scales $G m_p/(c^2 R) \sim 10^{-39}$ drops gravity out completely. Retained only as standalone flat-space phenomenology in [`SPECULATIVE_ROADMAP.md`](SPECULATIVE_ROADMAP.md). |
| **Open Theoretical and Observational Problems** | **Open** | (1) $\ell \ge 2$ angular/bulk perturbation spectrum and full non-perturbative UV graviton scattering $\hat{S}(E \gtrsim M_{\mathrm{Pl}})$; (2) Full nonlinear backreacted inner-horizon GR evolution beyond the `0.201 ms` UV-cutoff estimate; (3) UV derivation of $e_D \sim e_{\mathrm{EM}}$ and early-universe monopole/PBH initial conditions; (4) Dedicated $N$-body simulations of multi-Gyr cold subhalo streams at $m_{\gamma_D} = 0$; (5) Direct laboratory search for `109–127 μg` dark-sector cores. |

---

## Appendix A. Self-Contained Numerical Verification Script (`v1.0.0`)

Execute this single Python block in any environment with `numpy` and `scipy` (zero repository dependencies; verified with `python -I -W error`).

```python
"""Self-contained zero-dependency numerical verifier for Certified Patch Bounds (v1.0.0)."""
from decimal import Decimal, localcontext
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Shared Finite-Wall S^1 x S^2 RN Shooting Solver (r(0) = r(beta/2) = 1)
# ---------------------------------------------------------------------------
def solve_ket_wall(M: float, q: float, beta: float = 3.1, g1: float = 1.0, w_eta: float = 5.5, n_grid: int = 51):
    def g_prof(u: float) -> float:
        return g1 * (beta - 4.0 * u) / beta

    def shoot(a0: float, t_eval=None):
        def rhs(u, y):
            _, r, a, _, _ = y
            f = 1.0 - 2.0 * M / r + (q * q) / (r * r)
            if f <= 1e-6 or r <= 0.03:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            sf = math.sqrt(f)
            fp = 2.0 * M / (r * r) - 2.0 * q * q / (r ** 3)
            gu = g_prof(u)
            dtau = r * math.cos(a) / sf
            dr = r * sf * math.sin(a)
            da = (2.0 * sf + 0.5 * r * fp / sf) * math.cos(a) - gu / r
            return [dtau, dr, da, 2.0 * r * gu, 2.0 * (M - q * q / r) * dtau]

        def ev(u, y):
            r = y[1]
            f = 1.0 - 2.0 * M / r + (q * q) / (r * r) if r > 0.03 else -1.0
            return min(r - 0.03, f - 1e-6, 4.0 - r)
        ev.terminal, ev.direction = True, -1
        return solve_ivp(rhs, (0.0, 0.5 * beta), [0.0, 1.0, a0, 0.0, 0.0],
                         rtol=1e-9, atol=1e-11, max_step=0.06, events=ev, t_eval=t_eval)

    # Scan outward from alpha0 = 0 (convex branch first, then reflex branch)
    br = None
    for scan in (np.linspace(0.0, -1.48, 40), np.linspace(0.0, 0.85, 28)):
        prev_a, prev_v = None, None
        for a_try in scan:
            s = shoot(float(a_try))
            ok = s.success and abs(s.t[-1] - 0.5 * beta) < 1e-7
            v = float(s.y[1, -1] - 1.0) if ok else math.nan
            if prev_v is not None and math.isfinite(prev_v) and math.isfinite(v) and prev_v * v <= 0.0:
                br = (min(prev_a, float(a_try)), max(prev_a, float(a_try)))
                break
            prev_a, prev_v = float(a_try), v
        if br is not None:
            break
    assert br is not None, f"Wall closure failed for M={M}, q={q}, beta={beta}, g1={g1}"
    a_star = float(brentq(lambda a: float(shoot(a).y[1, -1] - 1.0), br[0], br[1], xtol=1e-10))
    t_eval = np.linspace(0.0, 0.5 * beta, n_grid) if n_grid > 2 else None
    sol = shoot(a_star, t_eval=t_eval)
    th1, th2 = -2.0 * a_star, 2.0 * float(sol.y[2, -1])
    r_min, r_max = float(np.min(sol.y[1])), float(np.max(sol.y[1]))
    i_over_p = float(sol.y[4, -1] + sol.y[3, -1]) - (th1 + th2) - (w_eta if q != 0.0 else 0.0)
    return {
        "alpha0": a_star, "theta1": th1, "theta2": th2, "I_over_P": i_over_p,
        "r_min": r_min, "r_max": r_max, "sigma": 3.0 * M - 2.0 * q * q / r_min,
        "u_grid": np.asarray(sol.t, dtype=float), "r_grid": np.asarray(sol.y[1], dtype=float),
    }


def wick_hessian_cholesky_min_eig(w_sol: dict, M: float, q: float, beta: float, g1: float):
    """Continuum-normalized (L^2 Sturm-Liouville) Wick conformal wall Hessian -H_face / du & Cholesky."""
    u_vec, r_vec = w_sol["u_grid"], w_sol["r_grid"]
    du = float(u_vec[1] - u_vec[0])
    um = 0.5 * (u_vec[:-1] + u_vec[1:])
    gm = g1 * (beta - 4.0 * um) / beta

    def i_off(rv: np.ndarray) -> float:
        rm = 0.5 * (rv[:-1] + rv[1:])
        dr = (rv[1:] - rv[:-1]) / du
        fm = 1.0 - 2.0 * M / rm + (q * q) / (rm * rm)
        fpm = 2.0 * M / (rm * rm) - 2.0 * (q * q) / (rm ** 3)
        sfm = np.sqrt(fm)
        al = np.arcsin(dr / (rm * sfm))
        ca = np.cos(al)
        l_bulk = (M - (q * q) / rm) * rm * ca / sfm
        l_gh = -(rm * rm) * (2.0 * sfm + 0.5 * rm * fpm / sfm) * ca - 2.0 * rm * dr * al
        l_src = 2.0 * rm * gm  # p_york = 1/3 => 2/(3*(1-2p)) = 2, r^(3-6p) = r
        return 2.0 * float(np.sum(l_bulk + l_gh + l_src) * du)

    f0 = i_off(r_vec)
    n_int, eps = len(r_vec) - 2, 1e-5
    hess = np.zeros((n_int, n_int), dtype=float)
    eye = np.eye(len(r_vec), dtype=float)
    for i in range(n_int):
        ei = eye[i + 1]
        fp, fm = i_off(r_vec + eps * ei), i_off(r_vec - eps * ei)
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps * eps)
        if i + 1 < n_int:
            ej = eye[i + 2]
            hij = (
                i_off(r_vec + eps * ei + eps * ej) - i_off(r_vec + eps * ei - eps * ej)
                - i_off(r_vec - eps * ei + eps * ej) + i_off(r_vec - eps * ei - eps * ej)
            ) / (4.0 * eps * eps)
            hess[i, i + 1] = hess[i + 1, i] = hij
    wick_h = -hess / du  # Continuum L^2 normalization (grid-spacing independent)
    min_eig = float(np.linalg.eigvalsh(wick_h)[0])
    try:
        np.linalg.cholesky(wick_h)
        chol_ok = True
    except np.linalg.LinAlgError:
        chol_ok = False
    return min_eig, chol_ok


# ---------------------------------------------------------------------------
# CHECK 1: Default Cap, 260-Digit Stieltjes Crash/Rescue at P=25 & P_0=17.13
# ---------------------------------------------------------------------------
ALPHA_EM = 1.0 / 137.035999084
P0_BENCH = 1.0 / (8.0 * ALPHA_EM)  # 17.1295 at e_D = e_EM
cap = solve_ket_wall(0.0, 0.0, n_grid=2)
mono85 = solve_ket_wall(0.85, 1.0, n_grid=2)
I2_wh = -2.0 * 5.5
assert abs(cap["I_over_P"] - (-4.58799)) < 2e-4
assert 2.0 * cap["I_over_P"] - I2_wh > 1.80
assert 2.0 * mono85["I_over_P"] - I2_wh < -4.0

def stieltjes_c0_m1_signs(i1_over_p: float, P: float = 25.0, w_eta: float = 5.5,
                          mults=(1.0, 1.0, 1.0, 1.0, 1.0), canonical_1loop: bool = False):
    with localcontext() as ctx:
        ctx.prec = 260
        Pd = Decimal(str(P))
        two_pi_P = Decimal(str(2.0 * math.pi * P))
        exps = [-i1_over_p, 2.0 * w_eta, -2.0 * math.pi + 3.0 * w_eta,
                -4.0 * math.pi + 4.0 * w_eta, -6.0 * math.pi + 5.0 * w_eta]
        ks = []
        for n_idx, (ex, mu) in enumerate(zip(exps, mults), start=1):
            pref = Decimal(str(mu))
            if canonical_1loop:
                pref *= two_pi_P ** (Decimal(1) - Decimal(n_idx) / Decimal(2))
            ks.append(pref * (Decimal(str(ex)) * Pd).exp())
        k1, k2, k3, k4, k5 = ks
        m = [Decimal(1), Decimal(0), k2, k3, k4 + Decimal(3) * k2 * k2, k5 + Decimal(10) * k3 * k2]

        def ldlt_signs(mat):
            d0 = mat[0][0]
            l10, l20 = mat[1][0] / d0, mat[2][0] / d0
            d1 = mat[1][1] - l10 * l10 * d0
            l21 = (mat[2][1] - l20 * l10 * d0) / d1
            d2 = mat[2][2] - l20 * l20 * d0 - l21 * l21 * d1
            return [1 if d > 0 else -1 for d in (d0, d1, d2)]

        C0 = [[m[a + b] for b in range(3)] for a in range(3)]
        M1 = [[k1 * m[a + b] + m[a + b + 1] for b in range(3)] for a in range(3)]
        return ldlt_signs(C0), ldlt_signs(M1)

prefactor_cases = [
    ("tree", (1.0, 1.0, 1.0, 1.0, 1.0), False),
    ("1-loop (2piP)^(1-n/2)", (1.0, 1.0, 1.0, 1.0, 1.0), True),
    ("O(10) break N3x10", (1.0, 1.0, 10.0, 1.0, 1.0), True),
    ("O(10) break N3/10", (1.0, 1.0, 0.1, 1.0, 1.0), True),
    ("O(10) break N2x10,N4/10", (1.0, 10.0, 1.0, 0.1, 1.0), True),
    ("O(10) worst-case cap", (10.0, 0.1, 0.1, 10.0, 0.1), True),
    ("O(10) worst-case mono", (0.1, 10.0, 10.0, 0.1, 10.0), True),
]
for p_val in (25.0, P0_BENCH):
    for _lbl, mults, can1 in prefactor_cases:
        c0_c, m1_c = stieltjes_c0_m1_signs(cap["I_over_P"], P=p_val, mults=mults, canonical_1loop=can1)
        c0_m, m1_m = stieltjes_c0_m1_signs(mono85["I_over_P"], P=p_val, mults=mults, canonical_1loop=can1)
        assert c0_c == [1, 1, 1] and m1_c == [1, -1, 1]
        assert c0_m == [1, 1, 1] and m1_m == [1, 1, 1]
print(f"[1/11] PASS: Finite-wall ODE & 260-digit Stieltjes crash/rescue survive all {len(prefactor_cases)} tree + 1-loop O(10) checks at P=25 and P_0={P0_BENCH:.2f}.")

# ---------------------------------------------------------------------------
# CHECK 2: Self-Certified M_kink & Born-Infeld Point-Geon Collapse
# ---------------------------------------------------------------------------
m_kink_def = float(brentq(lambda m: solve_ket_wall(m, 1.0, n_grid=2)["theta1"], 0.90, 0.995, xtol=1e-7))
assert abs(m_kink_def - 0.967236) < 2e-5
b_bi = 1.0
e_bi = lambda r: b_bi / (math.sqrt((b_bi * r * r) ** 2 + 1.0) + b_bi * r * r)
m_self_bi = (math.gamma(0.25) ** 2) / (6.0 * math.sqrt(math.pi)) * math.sqrt(b_bi)
r_wh_bi = math.sqrt(1.0 - 1.0 / (4.0 * b_bi * b_bi))
j_out_bi = m_self_bi - quad(e_bi, 0.0, r_wh_bi, epsabs=1e-12, epsrel=1e-12)[0]
m_ext_bi = 0.5 * r_wh_bi + j_out_bi
fp_err = abs(2.0 * (m_ext_bi - j_out_bi) / (r_wh_bi ** 2) - 2.0 * e_bi(r_wh_bi) / r_wh_bi)
assert fp_err < 1e-13 and 1.0 - 2.0 * b_bi < 0.0 and m_self_bi > m_ext_bi
print(f"[2/11] PASS: M_kink={m_kink_def:.6f} & BI Point-Geon Collapse (M_self={m_self_bi:.4f} > M_ext={m_ext_bi:.4f}).")

# ---------------------------------------------------------------------------
# CHECK 3: Convex-Kink Pinch-Off at (3.5, 2.5) & Continuum -H_face/du Stability
# ---------------------------------------------------------------------------
m_nec_35_25 = float(brentq(lambda m: solve_ket_wall(m, 1.0, beta=3.5, g1=2.5, n_grid=2)["sigma"], 0.76, 0.86, xtol=1e-5))
m_kink_35_25 = float(brentq(lambda m: solve_ket_wall(m, 1.0, beta=3.5, g1=2.5, n_grid=2)["theta1"], 0.70, 0.84, xtol=1e-5))
crash_35_25 = 2.0 * solve_ket_wall(0.0, 0.0, beta=3.5, g1=2.5, n_grid=2)["I_over_P"] - I2_wh
assert crash_35_25 > 1.4 and (m_kink_35_25 - m_nec_35_25) < -0.04

reflex_masses = (0.85, 0.88, 0.90, 0.92, 0.95, 0.98)
reflex_all_stable = True
reflex_all_rescue = True
eig_m90_n51 = None
print(f"[3/11] Pinch-off at (3.5, 2.5): M_kink={m_kink_35_25:.4f} < M_NEC={m_nec_35_25:.4f} (width={m_kink_35_25 - m_nec_35_25:+.4f}, crash={crash_35_25:+.3f} P).")
print("       Reflex-Corner Continuum Radial-Wall Hessian Stability at (beta=3.5, g1=2.5):")
for m_ref in reflex_masses:
    w_ref = solve_ket_wall(m_ref, 1.0, beta=3.5, g1=2.5, n_grid=51)
    min_eig, chol_ok = wick_hessian_cholesky_min_eig(w_ref, m_ref, 1.0, beta=3.5, g1=2.5)
    if abs(m_ref - 0.90) < 1e-9:
        eig_m90_n51 = min_eig
    pos_gap = 2.0 * w_ref["I_over_P"] - I2_wh
    c0_r, m1_r = stieltjes_c0_m1_signs(w_ref["I_over_P"])
    mode_ok = bool(chol_ok and min_eig > 25.0)
    rescue_ok = bool(pos_gap < 0.0 and c0_r == [1, 1, 1] and m1_r == [1, 1, 1])
    assert w_ref["theta1"] < 0.0 and w_ref["sigma"] > 0.0 and mode_ok and rescue_ok
    reflex_all_stable = reflex_all_stable and mode_ok
    reflex_all_rescue = reflex_all_rescue and rescue_ok
    print(f"         M={m_ref:.2f}: Theta_1={w_ref['theta1']:+.4f} (<0), min_eig(-H_face/du)={min_eig:+.2f} (Cholesky={chol_ok}), 2I_knot-I_2={pos_gap:+.4f} P, M1={m1_r}")

# Grid-refinement continuum convergence check at M = 0.90 (n_grid = 51 vs 101)
w_ref_101 = solve_ket_wall(0.90, 1.0, beta=3.5, g1=2.5, n_grid=101)
eig_m90_n101, chol_101 = wick_hessian_cholesky_min_eig(w_ref_101, 0.90, 1.0, beta=3.5, g1=2.5)
grid_rel_diff = abs(eig_m90_n51 - eig_m90_n101) / eig_m90_n101
assert chol_101 and grid_rel_diff < 0.02
print(f"[3/11] PASS: Reflex-corner radial modes stable? {reflex_all_stable} | Rescue positivity? {reflex_all_rescue} | M=0.90 grid check (n=51 vs 101): {eig_m90_n51:.2f} vs {eig_m90_n101:.2f} ({100*grid_rel_diff:.2f}% diff).")

# ---------------------------------------------------------------------------
# CHECK 4: Grid-Independent Gentle Convex-Wall Mass Band (g1 = 1.0)
# ---------------------------------------------------------------------------
beta_off = float(brentq(lambda b: 2.0 * solve_ket_wall(0.0, 0.0, beta=b, g1=1.0, n_grid=2)["I_over_P"] - I2_wh, 4.0, 5.2, xtol=1e-4))
m_nec_off = float(brentq(lambda m: solve_ket_wall(m, 1.0, beta=beta_off, g1=1.0, n_grid=2)["sigma"], 0.78, 0.95, xtol=1e-5))
m_kink_off = float(brentq(lambda m: solve_ket_wall(m, 1.0, beta=beta_off, g1=1.0, n_grid=2)["theta1"], 0.85, 0.99, xtol=1e-5))
assert 4.70 < beta_off < 4.82 and 0.845 < m_nec_off < 0.860 and 0.950 < m_kink_off < 0.965
print(f"[4/11] PASS: Gentle convex-wall band (beta <= {beta_off:.3f}): M_hat in [{m_nec_off:.4f}, {m_kink_off:.4f}].")

# ---------------------------------------------------------------------------
# CHECK 5: Regular r = 0 Core Selection (k=12 Sharp Melt vs k=1 Fuzzy Leak)
# ---------------------------------------------------------------------------
def c_k(k: int) -> float:
    return (quad(lambda u: 0.5 * u * u / ((1.0 + u ** (2 * k)) ** (2.0 / k)), 0.0, 1.0)[0]
            + quad(lambda t: 0.5 / ((1.0 + t ** (2 * k)) ** (2.0 / k)), 0.0, 1.0)[0])

m_mid = 0.5 * (m_nec_off + m_kink_off)
a1, a12 = c_k(1) / m_mid, c_k(12) / m_mid
leak_k1, leak_k12 = abs(1.0 - (1.0 + a1 ** 2) ** (-2.0)), abs(1.0 - (1.0 + a12 ** 24) ** (-1.0 / 6.0))
assert leak_k1 > 0.25 and leak_k12 < 0.001
print(f"[5/11] PASS: At band midpoint M={m_mid:.4f}: a12={a12:.5f}, k=12 leak={leak_k12:.5f} (PASS) vs k=1 leak={leak_k1:.3f} (REJECT).")

# ---------------------------------------------------------------------------
# CHECK 6: Dark-Sector Mass Band & Fixed Force-to-Gravity Ratio
# ---------------------------------------------------------------------------
M_PL_G, M_PL_GEV, L_PL_CM = 2.176434e-5, 1.22089e19, 1.616255e-33
E_EM = math.sqrt(4.0 * math.pi * ALPHA_EM)
M_EXT_EEM_G = (math.sqrt(math.pi) / E_EM) * M_PL_G
m_lo_ug = m_nec_off * M_EXT_EEM_G * 1e6
m_hi_ug = m_kink_off * M_EXT_EEM_G * 1e6
f_lo, f_hi = 1.0 / (m_kink_off ** 2), 1.0 / (m_nec_off ** 2)
assert 105.0 < m_lo_ug < 112.0 and 118.0 < m_hi_ug < 126.0 and 1.05 < f_lo < f_hi < 1.42
print(f"[6/11] PASS: Dark-sector mass band (e_D = e_EM): {m_lo_ug:.1f}-{m_hi_ug:.1f} ug (M_ext={M_EXT_EEM_G*1e6:.2f} ug), F_dark/F_grav={f_lo:.2f}-{f_hi:.2f}x.")

# ---------------------------------------------------------------------------
# CHECK 7: Bullet Cluster Collective Dark-Plasma & 64 pc Screening (Dual Caveat)
# ---------------------------------------------------------------------------
G_CGS, C_CGS = 6.67430e-8, 2.99792458e10
xs = np.linspace(0.005, 3.5, 4000)
r_th = 0.5  # Bullet Cluster sigma_v / v0 = 1000 / 2000 (assuming 50/50 neutral halo)
one_m = 1.0 - r_th * r_th
b_c = 2.0 * (xs ** 2) * one_m - 4.0 * (xs ** 2) - 1.0
c_c = (xs ** 4) * (one_m ** 2) - (xs ** 2) * one_m
y2_lo = 0.5 * (-b_c - np.sqrt(np.maximum(b_c * b_c - 4.0 * c_c, 0.0)))
g_warm_over_wp = float(np.sqrt(np.max(np.maximum(-y2_lo, 0.0))))
wp_core = math.sqrt(4.0 * math.pi * G_CGS * 1.0e-24 / (0.82062 ** 2))  # Heaviside-Lorentz omega_p = sqrt(n*g_D^2/M)
t_cross_core = (0.3 * 3.085677581e24) / 4.0e8
efolds_2s_warm = (g_warm_over_wp * wp_core) * t_cross_core
efolds_weibel = ((4.0e8 / C_CGS) * wp_core) * t_cross_core
assert efolds_2s_warm < 1.0 and efolds_weibel < 0.05
# Optional ultra-light dark photon m = 1e-25 eV (note: dual dark-electric branch has alpha_D^dual ~ 34.3)
lam_screen_cm = 1.973269804e-5 / 1.0e-25
lam_screen_pc = lam_screen_cm / 3.085677581e18
m_rw_planck = ((math.sqrt(math.pi) / E_EM) * L_PL_CM) / lam_screen_cm
alpha_d_dual = 1.0 / (4.0 * ALPHA_EM)
assert 63.5 < lam_screen_pc < 64.5 and 4.7e-53 < m_rw_planck < 4.9e-53 and 34.0 < alpha_d_dual < 34.5
print(f"[7/11] PASS: Bullet plasma (50/50 neutral): warm two-stream={efolds_2s_warm:.2f} e-folds (<1, Landau-conservative), Weibel={efolds_weibel:.3f}, lam_screen={lam_screen_pc:.2f} pc (alpha_D^dual={alpha_d_dual:.1f}).")

# ---------------------------------------------------------------------------
# CHECK 8: Cosmological Relic-Abundance Channels (incl. Sparse PBH Accretion)
# ---------------------------------------------------------------------------
m_knot_g = 0.5 * (m_lo_ug + m_hi_ug) * 1e-6
m_knot_gev = m_knot_g / 1.78266192e-24
h_inf_max_gev = math.sqrt(8.0 * math.pi / 3.0) * ((1.6e16) ** 2) / M_PL_GEV
assert m_knot_gev / h_inf_max_gev > 5.0e5  # Adiabatic gravitational production ruled out
tau_pbh_1e4 = 4.0e-28 * ((1.0e4) ** 3)
t_form_1e4 = 0.12 * M_PL_GEV * math.sqrt(M_PL_G / 1.0e4)
beta_pbh_1e4 = (1.0e4 / m_knot_g) * (0.8e-9 / t_form_1e4)
assert tau_pbh_1e4 < 1.0e-10 and 1e-17 < beta_pbh_1e4 < 1e-13
print(f"[8/11] PASS: Relic channels: adiabatic grav excluded (M/H={m_knot_gev/h_inf_max_gev:.1e}); PBH 1e4g tau={tau_pbh_1e4:.1e}s, beta={beta_pbh_1e4:.1e} (needs sub-dom. Ch.2 bath).")

# ---------------------------------------------------------------------------
# CHECK 9: Excluded Proton-vs-Planck SU(2)_L Scale Check
# ---------------------------------------------------------------------------
r_w_fm = ((math.sqrt(math.pi) / E_EM) * L_PL_CM) * 1e13
lam_w_fm = 0.1973269804 / 80.377
mw_times_rw = r_w_fm / lam_w_fm
assert mw_times_rw < 1e-15  # W boson is unscreened on the Planck cavity wall
print(f"[9/11] PASS: Confirmed SU(2)_L exclusion: m_W * R_w = {mw_times_rw:.2e} << 1 (unscreened on Planck wall).")

# ---------------------------------------------------------------------------
# CHECK 10: Effective UV-Cutoff Inner-Horizon Curvature Timescale (10-M_sun BH)
# ---------------------------------------------------------------------------
M_SUN = 1.98847e33
r_s = 2.0 * G_CGS * (10.0 * M_SUN) / (C_CGS ** 2)
r_p, r_m = 0.5 * r_s * (1.0 + math.sqrt(0.75)), 0.5 * r_s * (1.0 - math.sqrt(0.75))
t_efold_ms = 1000.0 / (C_CGS * (r_p - r_m) / (2.0 * r_m * r_m))
r0_cm = (math.sqrt(math.pi) / E_EM) * L_PL_CM
K_melt = (8.0 / (3.0 * (a12 ** 8))) / (r0_cm ** 4)
K_init = 48.0 * ((0.5 * r_s) ** 2) / (r_m ** 6)
t_rip = (0.5 * math.log(1e52 / K_init) - math.log(1e-12)) * t_efold_ms
t_melt = (0.5 * math.log(K_melt / K_init) - math.log(1e-12)) * t_efold_ms
assert 0.10 < t_rip < 0.12 and 0.19 < t_melt < 0.21
print(f"[10/11] PASS: 10-M_sun BH inner-horizon UV-cutoff timescale (a12={a12:.5f}): nuclear-rip at {t_rip:.3f} ms, K_melt cutoff at {t_melt:.3f} ms (K_melt={K_melt:.2e} cm^-4).")

# ---------------------------------------------------------------------------
# CHECK 11: Underground Laboratory Target Card (Z_1 Branch A, Species-Split CH2)
# ---------------------------------------------------------------------------
HBAR_C_MEV_CM, A0_CM, HARTREE_EV = 1.973269804e-11, 5.291772109e-9, 27.211386245
V_BOHR_CMS, M_E_MEV, M_P_MEV, AMU_MEV, N_AVO = ALPHA_EM * C_CGS, 0.51099895, 938.272088, 931.494102, 6.02214076e23
RHO_03_GCM3 = 0.30 * 1.78266192e-24
V_MEAN_CMS, SEC_YR = 2.60e7, 3.15576e7
M_BAND_LO_G = m_lo_ug * 1e-6       # dynamic gentle-wall NEC floor (~108.6 ug)
M_BAND_HI_G = M_EXT_EEM_G          # dynamic M_ext ceiling (~127.39 ug)
M_BAND_MID_G = 0.5 * (M_BAND_LO_G + M_BAND_HI_G)
n_mid = RHO_03_GCM3 / M_BAND_MID_G
spacing_mid_km = (1.0 / (n_mid * 1e15)) ** (1.0 / 3.0)
phi_lo_m2_yr = (RHO_03_GCM3 / M_BAND_HI_G) * V_MEAN_CMS * SEC_YR * 1e4
phi_hi_m2_yr = (RHO_03_GCM3 / M_BAND_LO_G) * V_MEAN_CMS * SEC_YR * 1e4
assert 59.5 < spacing_mid_km < 61.5 and 0.033 < phi_lo_m2_yr < phi_hi_m2_yr < 0.042

# Low-velocity stopping power (Branch A: effective millicharge Z_1; Branch B: magnetic eps)
# CH2 splits Birks nuclear quenching by species: q_nr(1H) = 0.12, q_nr(12C) = 0.04.
def dedx_ch2_mica(mat: str, coup: float):
    beta = V_MEAN_CMS / C_CGS
    if mat == "ch2":
        rho, mw = 0.86, 14.027
        atoms = [(6, 12.011, 1.0, 0.0, 0.04), (1, 1.008, 2.0, 2.7928, 0.12)]
    else:
        rho, mw = 2.83, 398.31
        atoms = [
            (19, 39.098, 1.0, 0.3915, 1.0), (13, 26.982, 3.0, 3.6415, 1.0),
            (14, 28.085, 3.0, 0.12, 1.0), (8, 15.999, 12.0, 0.0, 1.0), (1, 1.008, 2.0, 2.7928, 1.0),
        ]
    n_mol = (rho / mw) * N_AVO
    e2 = ALPHA_EM * HBAR_C_MEV_CM
    da_e, da_n, da_qn, db_qn = 0.0, 0.0, 0.0, 0.0
    for z2, a2, mult, mu_nm, q_sp in atoms:
        na = n_mol * mult
        da_e += na * 8.0 * math.pi * HARTREE_EV * (A0_CM ** 2) * (coup * coup * z2) / ((coup ** (2.0 / 3.0) + z2 ** (2.0 / 3.0)) ** 1.5) * (V_MEAN_CMS / V_BOHR_CMS) * 1e-6
        m2 = a2 * AMU_MEV
        a_tf = 0.8853 * A0_CM / (((coup ** (2.0 / 3.0) + z2 ** (2.0 / 3.0)) ** 0.5) if coup > 0.1 else (z2 ** (1.0 / 3.0)))
        r_nuc = 1.2e-13 * (a2 ** (1.0 / 3.0))
        elss = (a_tf * 0.5 * m2 * beta * beta) / max(coup * z2 * e2, 1e-45)
        sn = (0.5 * math.log(1.0 + 1.1383 * elss)) / (elss + 0.01321 * (elss ** 0.21226) + 0.19593 * math.sqrt(elss)) if elss <= 30.0 else math.log(elss) / (2.0 * elss)
        d_zbl = na * (4.0 * math.pi * a_tf * coup * z2 * e2) * sn
        qm = min(2.0 * m2 * beta, math.sqrt(3.0) * HBAR_C_MEV_CM / r_nuc)
        xi = qm * a_tf / HBAR_C_MEV_CM
        d_born = na * (4.0 * math.pi * ((coup * z2 * e2) ** 2)) / (m2 * beta * beta) * 0.5 * (math.log(1.0 + xi * xi) - (xi * xi) / (1.0 + xi * xi))
        da_sp = min(d_zbl, d_born)
        da_n += da_sp
        da_qn += q_sp * da_sp
        if mu_nm > 0.0:
            mu_g = mu_nm * (0.25 * coup) * (HBAR_C_MEV_CM ** 2) / M_P_MEV
            db_qn += q_sp * na * (math.pi / 3.0) * (mu_g ** 2) * (qm ** 2) / (m2 * (beta ** 2) * (HBAR_C_MEV_CM ** 2))
    ne = sum(n_mol * mult * z2 for z2, _, mult, _, _ in atoms)
    kf = (3.0 * (math.pi ** 2) * ne) ** (1.0 / 3.0)
    bf = (HBAR_C_MEV_CM * kf) / M_E_MEV
    db_e = (0.5 * math.pi * ne * (coup ** 2) * (HBAR_C_MEV_CM ** 2)) / M_E_MEV * (beta / bf) * max(0.5, math.log(2.0 * kf * A0_CM) - 0.5)
    return da_e + da_qn, db_e + db_qn, da_n, da_qn

juno_a_m2 = math.pi * (17.7 ** 2)
juno_l_avg_cm = (4.0 / 3.0) * 1770.0
juno_5yr_lo, juno_5yr_hi = 5.0 * juno_a_m2 * phi_lo_m2_yr, 5.0 * juno_a_m2 * phi_hi_m2_yr
juno_thr = 1.0 / juno_l_avg_cm
juno_cons_thr = 20.0 / juno_l_avg_cm
juno_z1_a = 10.0 ** float(brentq(lambda lp: dedx_ch2_mica("ch2", 10.0 ** lp)[0] - juno_thr, -10.0, -1.0, xtol=1e-6))
juno_eps_b = 10.0 ** float(brentq(lambda lp: dedx_ch2_mica("ch2", 10.0 ** lp)[1] - juno_thr, -10.0, -1.0, xtol=1e-6))
juno_cons_z1_a = 10.0 ** float(brentq(lambda lp: dedx_ch2_mica("ch2", 10.0 ** lp)[3] - juno_cons_thr, -10.0, -0.5, xtol=1e-6))
max_e_ev = 2.0 * (M_E_MEV * 1e6) * ((V_MEAN_CMS / C_CGS) ** 2)
juno_dark_hits = 18000.0 * 30000.0 * (juno_l_avg_cm / V_MEAN_CMS)
tpc_5yr_hi = 5.0 * 1.7 * phi_hi_m2_yr
# Paleo 100 cm^2 slab -> Cauchy two-sided A_proj = A/2 = 50 cm^2 = 50e-4 m^2
paleo_500myr_lo = 5.0e8 * 50.0e-4 * phi_lo_m2_yr
paleo_nano_z1_a = 10.0 ** float(brentq(lambda lp: dedx_ch2_mica("mica", 10.0 ** lp)[2] - 0.1, -10.0, -1.0, xtol=1e-6))
wc_dv_mid_cms = (2.0 * G_CGS * M_BAND_MID_G) / (1.0 * V_MEAN_CMS)
assert juno_5yr_lo > 165.0 and 1.15e-3 < juno_z1_a < 1.35e-3 and 3e-3 < juno_eps_b < 7e-3
assert 0.75 < max_e_ev < 0.80 and juno_dark_hits > 40000.0 and 1.65e-2 < juno_cons_z1_a < 1.80e-2
assert tpc_5yr_hi < 0.5 and paleo_500myr_lo > 8e4 and 5e-3 < paleo_nano_z1_a < 2e-2
assert 5.5e-19 < wc_dv_mid_cms < 6.6e-19
print(f"[11/11] PASS: Lab Target Card (v1.0.0): spacing={spacing_mid_km:.1f} km; JUNO_opt(Z1={juno_z1_a:.2e}, epsB={juno_eps_b:.2e}), JUNO_cons_20MeV_nuc(Z1={juno_cons_z1_a:.2e}, dark_hits={juno_dark_hits:.0f}); TPC={tpc_5yr_hi:.2f}/5yr (flux-ltd); Paleo={paleo_500myr_lo:.0f}+/500Myr (100cm^2 slab, nano Z1={paleo_nano_z1_a:.2e}); Windchime dv={wc_dv_mid_cms:.2e} cm/s.")
print("=== ALL 11 STANDALONE v1.0.0 VERIFICATION CHECKS PASSED ===")
```
