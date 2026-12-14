# Direction A Plan: Broadcast ("Telemetry Desk")

## 1. Concept
A high-precision sports-data broadcast control room and stadium timing tower inspired by Opta, The Athletic, ESPN Stats, and F1/Omega live telemetry graphics. Instead of muted academic cards, the interface presents walk-forward model validation as live-grade broadcast evidence: giant condensed delta numerals, lower-third verdict chyrons, engineered pitch and court SVG line-work, and a horizontal timing-tower scoreboard.

## 2. Typography Pairing (Self-Hosted, SIL OFL)
- **Display Face:** `Barlow Condensed` (weights 700, 800 via `@fontsource/barlow-condensed`, Latin subset).
- **Text & Data Face:** `IBM Plex Sans` (weights 400, 500, 600 via `@fontsource/ibm-plex-sans`) paired with `IBM Plex Mono` (weights 500, 600 via `@fontsource/ibm-plex-mono`) with `font-variant-numeric: tabular-nums`.
- **Justification:** `Barlow Condensed` delivers authentic stadium-scoreboard compression so `120px to 220px` hero deltas command the viewport without wrapping, while `IBM Plex Sans` and `IBM Plex Mono` provide clinical, engineered legibility across dense confidence intervals and lower-third telemetry readouts.

## 3. Palette (Light and Dark, Designed Independently)
- **Dark Theme ("Studio Control Room"):**
  - Ground `#0D1117`, Primary Deck `#161C24`, Elevated Deck `#1E2631`, Hairline Border `#2C3746`
  - Primary Ink `#F2F5F8`, Muted Ink `#95A2B3` (6.3:1 on `#161C24`)
  - Signal Lime `#C8FF32` (primary highlight on dark; `#111822` ink when used as badge fill), Broadcast Cyan `#38BDF8` (Elo / Hit), Signal Amber `#F59E0B` (Poisson / Miss), Neutral Slate `#94A3B8` (Zero-crossing / Inconclusive)
- **Light Theme ("Matchday Sheet"):**
  - Ground `#F4F5F2`, Primary Deck `#FFFFFF`, Secondary Deck `#EAECE6`, Hairline Border `#CBD2C9`
  - Primary Ink `#111822`, Muted Ink `#4B5768` (6.8:1 on `#FFFFFF`)
  - Turf Forest `#0E5A36` (primary text accent, 7.8:1 on `#FFFFFF`), Signal Lime `#C8FF32` (badge/tag fill paired strictly with `#111822` ink), Broadcast Cobalt `#0B5CAD` (Elo / Hit, 6.6:1), Burnt Amber `#9A4D00` (Poisson / Miss, 6.0:1)

## 4. Motion Language
- **Signature Curve:** Mechanical snap `cubic-bezier(0.16, 1, 0.3, 1)`.
- **Durations & Stagger:** `180ms` for interactive deck/tab switches and hover feedback; `420ms` `clip-path` wipe reveals on lower-third chyrons; `35ms` stagger across timing-tower rows; `0ms` lag on keyboard `ArrowLeft`/`ArrowRight` sequence scrubbing.
- **Reduced Motion:** `prefers-reduced-motion: reduce` disables `clip-path` wipes and transforms, rendering the final state immediately.

## 5. Hero Objects & Screens
- **Overview (`index.html`):**
  - **Hero Stage:** Full-width broadcast deck with subtle pitch/court architectural SVG line-work, `140px to 210px` condensed delta numeral (`-0.0728`), `verdict.js` generated chyron, and sample-scope pill (`3,191 held-out matches`).
  - **Paired-Bootstrap Stadium Gauge:** D3 SVG whisker plot anchored to a bold `0.000` goalpost rule with distinct geometric markers (diamond for primary, filled circle for clear difference, hollow ring for zero-crossing), direct endpoint labels, hover + keyboard focus telemetry bar, and `"View as table"` toggle.
  - **Timing Tower Scoreboard:** Horizontal F1/Opta-style ranking ladder plotting Brier, Log Loss, RPS/ECE, and Accuracy visually with inline proportional bars, plus `"View as table"` semantic HTML table disclosure and yearly split chyrons.
- **Streaks (`streaks.html`):**
  - Explicit broadcast **"SAMPLE DATA (SEED 20261214)"** disclosure banner.
  - Giant `150px to 200px` longest-run numeral (`10` / `7`) paired with `verdict.js` band headline and a horizontal **Chance Null-Band Meter** (`p05`, `p50`, `p95` hatched corridor).
  - **60-Game Broadcast Sequence Strip:** Upward solid hit blocks vs downward outlined/hatched miss blocks with longest-run bracket, keyboard/pointer scrubber, pinned lower-third **Game Telemetry Inspector**, visual team-runs track, and `"View as table"` toggles.
