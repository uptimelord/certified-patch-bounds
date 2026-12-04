# Certified Patch Bounds — An Experimental "Knots and Bubbles" Blueprint

**An experimental math & physics notebook testing what shapes survive strict finite-bubble gravity bounds.**

> **What this repo is (and isn't):** This is **not** a finished physical theory or grand claim—it is an experimental blueprint built step-by-step from numerical stability bounds we tested in code, recording what broke, what survived, how those surviving shapes compare to real-world measurements, and where the open gaps still are.
>
> **Timestamped Ledger Notice:** Every tracked file in this repository is fingerprinted in [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt), and all 20 candidate models carry tamper-proof numerical certificates in [`certificates.json`](certificates.json).
>
> **Copyright (c) 2026 uptimelord. All rights reserved.**

---

## The Experiment in Plain English

In standard black-hole math, gravity crushes space down to an infinite spike at the dead center.

We set up an automated numerical sandbox around one constraint: **What shapes survive if the center has to stay smooth, and every finite "bubble wall" of space around it has to balance without buckling?**

We crash-tested **20 candidate designs** across **16 strict bubble walls**. **18 out of 20 broke.** Only **two** toy blueprints survived every wall—**"Knots"** and **"Bubbles"**—so we plugged real-sky and nuclear numbers into both to see where they break and where they line up with nature:

---

### 1. Knots *(Winner #1 — Dark-Matter Candidate)*
A **Knot** is a tiny dimple made of **pure empty space** with zero particles inside—instead of tearing into a black hole at the dead center, space "melts" smoothly.

- **Why it is heavy (not atom-sized):** Because a knot has no inner bubble wall, our bounds only let it hold together when gravity itself twists space tightly.
- **The "Eyelash" Test Window:** Checking Winner #1 against real-sky telescopes, colliding galaxies, the Big Bang, and underground detectors—assuming its hidden force has roughly the same strength as regular electricity and magnetism—narrows the surviving dark-matter test window down to **the weight of a single human eyelash** (`32` to `105` millionths of a gram), squeezed trillions of times narrower than an atom.
- **What that predicts:** Under those assumptions, knots never evaporate like tiny black holes, glide straight through colliding galaxies like ghosts, and would send roughly **one knot drifting quietly through an average bedroom every two years**—giving a concrete weight class that next-generation underground tanks and gravity sensors can test or rule out.

### 2. Bubbles *(Winner #2 — Ordinary-Matter Analog)*
A **Bubble** is a sharp pocket of space **holding matter particles inside**. Our wall tests rejected loose, unconfined nuclear matter—forcing matter particles inside this framework to sit inside sharp little bubbles.

- **One Bubble vs. One Real Proton:** Putting three quarks inside one bubble in everyday flat space (using the measured nuclear bag pressure, with zero extra tweaking) needs zero magnetic cushion (gravity is basically zero at one proton) and lands close to a real proton: **98.5%** on width, **100.0%** on the average proton/neutron weight scale, and **97.3%** on the magnetic ratio.
- **Why atoms stay separate:** Under this bag model, merging separate proton bubbles (like the 56 inside an Iron atom) into one big quark blob costs **extra energy**, leaving a safety wall that keeps Periodic Table atoms separate.
- **When a star dies:** Only when a collapsing star packs roughly a Sun's worth of protons together does gravity overcome that energy wall—merging separate bubbles into a city-sized **9.4-kilometer crushed star core**.

---

### 3. Checking the Rest of Nature's Menu *(What Fits & What's Still Open)*
- **Three Force Patterns Pass the Clean-Wall Rule:** Long-range tangled forces (`89.5%` wall leak) and blurry tails (`33.8%` leak) fail our bubble-wall bound. That leaves only three force patterns besides gravity that pass:
  1. *A clean single thread* $\to$ **Light, electricity, and dark-matter knots**.
  2. *A tangled force sealed inside a sharp bubble* $\to$ **Strong nuclear force** (protons & neutrons).
  3. *A tangled force that dies off ultra-fast before touching the wall* $\to$ **Weak radioactive decay**.
- **Electrons & Ghost Neutrinos:** Standard quantum charge balance requires pairing protons with electrons and neutrinos. Because electrons carry zero tangled nuclear force, they pass our wall test without needing a bubble and spread into wide atomic clouds **63,000 times wider** than the proton marble. Meanwhile, real neutrinos are over **2,000 times too light** to hold small galaxies together—so galaxies would still need something heavier like **Knots** for dark matter.
- **Three Copies of Matter:** Combining matter-antimatter, collider, and sharp-proton-bubble bounds pinches the number of duplicate particle families onto **3** (while a naive "drum overtones of a bubble" guess was **falsified** cleanly by our tests).
- **Honest Open Gaps:** Because this is a bounds-based blueprint rather than a complete micro-theory, several big pieces remain open and untested here: why pure geometry would pick the number `3`, why the three matter families have their exact `1 : 207 : 3,477` weights, why the weak force freezes at its specific softness, full microscopic quantum gravity, and real-time spinning or waving black-hole interiors.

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
