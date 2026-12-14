# Direction C Plan: ALTTEZ Brand Expressive ("Heritage Geometry")

## 1. Concept
A bold, confident execution of ALTTEZ's ratified Heritage Digital identity (`.design-ref/DESIGN.md` and `.design-ref/PRODUCT.md`). Depth and unmistakable identity come from oversized Sora 600 numerals, Coca-Cola-style full-bleed solid color blocking in ratified Cream, Deep Plum, Night Plum, and Carmine, and an original 45-degree stepped geometric language derived from the double-T architectural motif, without using unratified logo files or any banned startup tropes.

## 2. Typography Pairing (Self-Hosted, SIL OFL)
- **Display Face:** `Sora` (weights 400, 600 via `@fontsource/sora`, Latin subset; strictly capped at weight 600 per `DESIGN.md`, `line-height >= 1.05`, `letter-spacing: -0.01em`).
- **Text & Data Face:** `Source Sans 3` (weights 400, 500, 600 via `@fontsource/source-sans-3`, Latin subset) with `tabular-nums` on every metric and interval.
- **Justification:** `Sora` at `120px to 200px` weight `600` projects calm architectural authority without ExtraBold aggression, while `Source Sans 3` delivers clear tabular data legibility across dense statistical comparisons and mobile viewports.

## 3. Palette (Ratified Heritage Digital Tokens, Light & Dark)
- **Light Theme (Heritage Cream & Plum):**
  - Canvas `#F9F6F0`, Surface `#FFFFFF`, Deep Plum `#2B0D2E` (text & solid architectural hero field), Muted Plum `#655565`, Border `#D8CFD7`
  - Carmine `#C52148` (on-brand `#FFFFFF`; 5.3:1 on Cream), Info Cerulean `#315D82`, Success `#216B45`, Warning Ochre `#845100`
- **Dark Theme (Heritage Night):**
  - Night `#201124`, Night Panel `#351B39`, On-Night Cream `#F9F6F0`, Muted Lavender-Grey `#C9BACB`, Border `#523557`
  - Brand-on-Night `#FF8AA7` (text links/accents on Night; 7.2:1 on `#201124`), Solid Carmine `#C52148` blocks with `#FFFFFF` ink, Info `#7EB2DC`, Success `#6BD19A`, Warning `#F0B556`
- **Anti-reference rule:** ZERO purple/pink/violet gradients; depth comes strictly from solid overlapping architectural planes with 45-degree `clip-path` bevels and subtle plum-tinted shadows.

## 4. Motion Language
- **Signature Curve:** Ratified `--ease-expo: cubic-bezier(0.16, 1, 0.3, 1)` (`300ms` interactions, `900ms` architectural plane entrances/reveals).
- **Choreography:** Only `transform` and `opacity` animate; subtle GSAP ScrollTrigger plane shifts; static final state under `prefers-reduced-motion: reduce`.

## 5. Hero Objects & Screens
- **Overview (`index.html`):**
  - **Asymmetric 58/42 Color-Blocked Hero:** Left solid Deep Plum (`#2B0D2E`) / Night Panel (`#351B39`) plane with 45-degree beveled cut holding the single uppercase eyebrow (`DESIGN.md` rule), `130px to 190px` Sora 600 delta numeral (`-0.0728`), `verdict.js` statement, and `8px`-radius sport switcher buttons. Right 42% holds an original **Double-T Stepped Probability Monolith** (D3/SVG ascending architectural planes encoding real Brier error across models with a Carmine focal step).
  - **Stepped-Beam Paired-Difference Section:** Full-bleed surface band hosting the D3 paired-bootstrap whisker plot (45-degree diamond primary marks, hollow rings for zero-crossing intervals, direct labels, interactive inspector, `"View as table"` toggle).
  - **Architectural Step-Elevation Scoreboard:** Proportional horizontal plinths comparing Brier, Log Loss, and Accuracy visually with `"View as table"` semantic HTML table disclosure, yearly split strip, and bold Deep Plum footer.
- **Streaks (`streaks.html`):**
  - Explicit Heritage sample-data banner (`Sample data, seed 20261214`).
  - Asymmetric color-blocked hero with `140px to 190px` Sora 600 longest-run numeral (`10` / `7`), `verdict.js` band headline, and an original **45-degree Geometric Null-Band Prism** plotting observed run vs `p05-p95` chance band.
  - **60-Game Architectural Sequence Chart:** Bevel-capped solid hit columns rising above datum and outlined ochre miss columns dropping below datum, longest-run architectural frame, mouse + keyboard arrow inspector, visual team-runs plinths, and `"View as table"` toggles.
