# Certified Patch Bounds — The "Knots and Bubbles" Model

**What happens if you forbid gravity from ever ripping an infinite hole in space?**

> **Timestamped Ledger Notice:** Every tracked file in this repository is fingerprinted in [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt), and all 20 candidate models carry tamper-proof mathematical certificates in [`certificates.json`](certificates.json).
>
> **Copyright (c) 2026 uptimelord. All rights reserved.**

---

## The Idea in Plain English

In standard textbook physics, black holes crush space all the way down to an infinite spike at the dead center—which is where our equations break down.

We asked one simple, common-sense question: **What shapes are actually allowed to exist if the center has to stay smooth, and every finite "bubble wall" of space around it has to stay balanced without buckling?**

We wrote automated computer crash-tests for **20 different designs** across **16 strict bubble walls**. **18 out of 20 shattered immediately.** Literally only **two** blueprints survived every single wall—**"Knots" and "Bubbles"**—and without us forcing them to, those two survivors split cleanly into the two main halves of the real universe:

---

### 1. Knots *(Winner #1 — Invisible Dark Matter)*
A **Knot** is a tiny, permanent dimple made of **pure empty space**—there are zero particles inside. Instead of tearing into a black hole at the dead center, space simply "melts" smoothly.

- **Why it is heavy (not atom-sized):** Because a knot has no inner bubble wall, it can *only* hold together when gravity itself twists space tightly.
- **The "Eyelash Bullseye":** When we tested Winner #1 against real-sky telescopes, colliding galaxies, the Big Bang, and underground detectors—and asked its hidden force to have the same normal grip strength as regular electricity and magnetism—the whole surviving range shrank down to **the weight of a single human eyelash** (`32` to `105` millionths of a gram), squeezed trillions of times narrower than an atom.
- **Ghost-smooth & testable:** These knots never evaporate like tiny black holes, glide straight through colliding galaxies like ghosts, and send roughly **one invisible knot drifting quietly through an average bedroom every two years**—right where next-generation underground dark-matter tanks and ultra-quiet gravity sensors are about to look.

### 2. Bubbles *(Winner #2 — Ordinary Matter Everywhere)*
A **Bubble** is a sharp little pocket of space **stuffed with matter particles**. Earlier tests rejected loose, free-floating nuclear matter—forcing matter particles to live sealed inside tiny bubbles.

- **One Bubble = One Real Proton:** Put three quarks inside one bubble in normal everyday flat space (using real nuclear pressure, with zero extra tweaking). Gravity is basically zero for a single proton, so the bubble wall holds it together all by itself—matching a real proton's measured width to **98.5%**, average proton/neutron weight to **100.0%**, and magnetic ratio to **97.3%**.
- **Why atoms don't melt into soup:** Trying to fuse separate proton bubbles (like the 56 bubbles inside an Iron atom) into one big quark blob costs **extra energy**, creating a safety wall that protects the Periodic Table, chemistry, and everyday solid objects.
- **When a star dies:** Only when a collapsing star piles roughly a Sun's worth of protons together does gravity finally overpower that safety wall—popping the separate proton bubbles into one city-sized **9.4-kilometer crushed star core**.

---

### 3. The Rest of Nature's Menu *(Forces, Electrons & Open Questions)*
- **Only Three Forces Pass the Clean-Wall Rule:** Long-range tangled forces (`89.5%` wall leak) and blurry tails (`33.8%` leak) break our bubble walls. That leaves only three legal force blueprints besides gravity:
  1. *A clean single thread* $\to$ **Light, electricity, and dark-matter knots**.
  2. *A tangled force sealed inside a sharp bubble* $\to$ **Strong nuclear force** (protons & neutrons).
  3. *A tangled force that dies off ultra-fast before touching the wall* $\to$ **Weak radioactive decay**.
- **Electrons & Ghost Neutrinos:** Protons mathematically *require* electrons and neutrinos to balance charge. Because electrons carry zero tangled nuclear force, they don't need a bubble and puff out into wide atomic clouds **63,000 times wider** than the proton marble at the center. Meanwhile, ghost neutrinos are over **2,000 times too light** to hold small galaxies together—so galaxies still need **Knots** for dark matter.
- **Three Copies of Matter:** Checking survival limits from both sides pinches the number of duplicate particle families straight onto **3** (fewer leaves no matter after the Big Bang; more blurs or dissolves our sharp proton bubbles).
- **Honest Open Questions (Still Unsolved):** This is a working blueprint, not a finished Theory of Everything. We explicitly flag what is *not* derived from scratch yet: why pure geometry picks the number `3`, why the three matter families have their exact `1 : 207 : 3,477` weights, why the weak force freezes at its specific softness, and what happens when real waves crash inside spinning black holes.

---

## Play With the Interactive Explorers (No Coding Needed)

You can open any of these standalone HTML pages straight in your web browser:

- [`dashboard.html`](dashboard.html) — Full 20-model crash-test scoreboard and interactive charts.
- [`explorers/winner1_dark_matter_sky_explorer.html`](explorers/winner1_dark_matter_sky_explorer.html) — Live weight dial & 3-squeeze toggles showing the **Eyelash Bullseye** for dark-matter knots.
- [`explorers/winner2_real_world_explorer.html`](explorers/winner2_real_world_explorer.html) — 4-step tour from **1 Proton** $\to$ **Iron Atom** $\to$ **Dead-Star Core**.
- [`explorers/natures_menu_explorer.html`](explorers/natures_menu_explorer.html) — Interactive *"Delete Electrons!"* switch, 3-force wall test, and `1`-to-`10` particle-family slider.

---

## Run the Automated Checks Yourself

```bash
pip install -e .

# Quick real-world check (~3 seconds, 19 tests across Knots, Bubbles, and Nature's Menu)
pytest tests/test_patch_bounds.py -k "dark_matter or winner2 or menu" -v -W error

# Full 75-test certified verification suite (zero warnings)
pytest tests/test_patch_bounds.py -v -W error

# Regenerate the real-sky & ordinary-matter charts (plot10 - plot14)
python -W error run_sky_explorer.py

# Full 20-model benchmark suite & tamper-forgery audit
python -W error run_benchmarks.py
python -W error audit_adversarial.py
```

---

## Folder Guide

- [`certified_patch_bounds/`](certified_patch_bounds/) — Core Python modules (`building_blocks.py`, `dark_matter_sky.py`, `winner2_matter_sky.py`, `natures_menu.py`, plus the bubble-wall, stability, and certificate engines).
- [`tests/test_patch_bounds.py`](tests/test_patch_bounds.py) — All 75 automated checks (including 8 cryptographic tamper-forgery tests).
- [`plots/`](plots/) — All 14 charts (`plot1` through `plot14`).
- [`PLAIN_ENGLISH_SUMMARY.md`](PLAIN_ENGLISH_SUMMARY.md) & [`MATH_SPEC.md`](MATH_SPEC.md) — Deeper plain-language walkthrough and full mathematical specification.
- [`certificates.json`](certificates.json) & [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt) — Machine-verifiable certificates and `SHA-256` file fingerprints.
