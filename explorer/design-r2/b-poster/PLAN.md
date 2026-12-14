# Direction B Plan: Data Poster ("Probability Atlas")

## 1. Concept
An editorial scrollytelling data poster inspired by NYT Upshot, The Pudding, Reuters Graphics, and Apple's product-story pacing. Each section occupies a full-viewport narrative chapter driven by GSAP ScrollTrigger: 3,191 real held-out matches resolve from a generative dot field into observed outcome columns, the calibration and draw-bias story draws itself against the diagonal, and the Monte Carlo null band forms around the observed streak.

## 2. Typography Pairing (Self-Hosted, SIL OFL)
- **Display Face:** `Fraunces` (weights 400, 600, 700 via `@fontsource/fraunces`, Latin subset).
- **Text & Data Face:** `Plus Jakarta Sans` (weights 400, 500, 600 via `@fontsource/plus-jakarta-sans`) paired with `JetBrains Mono` (weights 400, 500 via `@fontsource/jetbrains-mono`) with `tabular-nums`.
- **Justification:** `Fraunces` brings unmistakable editorial broadsheet gravitas at `120px to 220px` scale so statistical verdicts read like investigative journalism rather than SaaS KPIs, while `Plus Jakarta Sans` and `JetBrains Mono` keep scrollytelling prose and bootstrap intervals crisp at every viewport width.

## 3. Palette (Light and Dark, Designed Independently)
- **Light Theme ("Archival Broadsheet"):**
  - Ground `#F7F4EC`, Alternating Chapter Band `#EFEAE0`, Card/Plate `#FBF9F4`, Hairline `#D5CEC0`
  - Primary Ink `#171614`, Muted Ink `#59554E` (6.5:1 on `#F7F4EC`)
  - Vermilion `#C83E2B` (primary accent / Poisson flaw, 5.1:1), Prussian Blue `#1C4E73` (Elo / Hit, 7.9:1), Raw Umber `#8C5A12` (Miss / Warning, 5.3:1), Mineral Sage `#2D6A4F` (Calibrated / Reference, 6.1:1)
- **Dark Theme ("Observatory Folio"):**
  - Ground `#101215`, Alternating Chapter Band `#181C21`, Hairline `#2B313A`
  - Primary Ink `#EFECE4`, Muted Ink `#9C978D` (6.2:1 on `#101215`)
  - Coral Vermilion `#F06449` (5.6:1), Cerulean Mist `#5EA9D6` (6.9:1), Warm Sand `#E3A94B` (7.8:1), Mineral Jade `#5BC094` (7.4:1)

## 4. Motion Language
- **Signature Curve:** Editorial deceleration `cubic-bezier(0.22, 1, 0.36, 1)`.
- **Scroll Choreography:** GSAP `ScrollTrigger` drives the Chapter 1 `<canvas>` match-dot transition (scattered field resolving into outcome columns), Chapter 2 SVG `stroke-dashoffset` calibration draw, and Chapter 3 whisker extension from `0.000`. All chapters render 100% legible static states before/without scroll and snap to final resting states under `prefers-reduced-motion: reduce`.
- **Interactive Feedback:** `220ms` focus/hover transitions and anchored tooltips positioned via `getBoundingClientRect()` for both pointer and keyboard navigation.

## 5. Hero Objects & Screens
- **Overview (`index.html`):**
  - **Chapter 1 (Generative Match Field):** High-DPI `<canvas>` plotting all 3,191 held-out matches (or 7,611 Diagnosis / 7,764 NBA) resolving on scroll into observed Home 46.7% / Draw 23.3% / Away 30.0% columns, paired with giant `140px to 220px` Fraunces numeral and `verdict.js` thesis.
  - **Chapter 2 (Draw-Bias & Calibration Plate):** Full-viewport SVG plate contrasting Elo ordinal (`0.224` mean draw vs `0.233` observed) against the flat Poisson draw curve (`0.44 -> 29%`, `0.53 -> 23%`) with consistency band and leader-line annotation (and ECE/Brier progression for NBA).
  - **Chapter 3 (Paired-Bootstrap Evidence Plate):** Editorial forest plot with capped 95% CI whiskers around `0.000`, direct labels, keyboard/pointer inspector, and `"View as table"` toggle.
  - **Chapter 4 (Dot-Strip Scoreboard & Colophon):** Parallel horizontal dot-strip across Brier, Log Loss, and Accuracy with `"View as table"` HTML table disclosure.
- **Streaks (`streaks.html`):**
  - Explicit archival sample-data disclosure banner (`Seed 20261214`).
  - **Chapter 1:** Giant Fraunces run numeral (`10` / `7`) + `verdict.js` headline beside a generative **Null-Band Envelope** (2,000-trial chance distribution curve + dashed `p05`/`p95` limits).
  - **Chapter 2:** Full-bleed **60-Game Sequence Atlas** (stem-and-dot/bar ribbon above/below baseline, longest-run corridor, anchored tooltip for both mouse and keyboard arrows, margin-note inspector, visual team-runs strip, and `"View as table"` toggles).
