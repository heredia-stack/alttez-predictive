# Stage 2 Design Critique: ALTTEZ Predictive Explorer

## 1. Review Against the Ban List and Heritage Digital Anti-References

- **Ban list compliance:** Zero purple/violet/pink gradients, zero `backdrop-filter`, zero emojis, zero `#000` pure black, zero cards inside cards, zero round pills or 24 px radii (maximum radius is `4px`), three greys plus one border (`#5B4C5D`, `#847586`, `#EAE3DA`, `#D8CFD7`), five discrete font sizes (`12, 16, 20, 28, 40` px), no Inter/Roboto/system default look, no glowing shadows, no shimmer skeletons or counting-up numbers, no external CDNs.
- **Heritage Digital alignment:** Cream paper (`#F9F6F0`), deep plum ink (`#2B0D2E`), single carmine accent (`#C52148`) per view, Sora 600 wordmark (`ALTTEZ Predictive`) and display headings paired with Source Sans 3 body/UI and `tabular-nums` on every numeric column and interval.
- **Data honesty:** Overview loads only verified numbers from `README.md`, `docs/validation_soccer.md`, and `docs/nba.md` via `explorer/prototype/data/overview-data.json` and cites the source markdown and CLI command in the page. Streaks loads deterministic synthetic sequences from `explorer/design/make-sample.mjs` (seed `20261214`) and displays an explicit sample-data disclosure banner above the first chart.

---

## 2. Token Checker, Budgets, and Accessibility Verification

### 2.1 `check-tokens.mjs` Results (Post-Final Edit)
- `node explorer/design/check-tokens.mjs --fixtures`: **PASS** (`sloppy.html`: 22 violations across all 12 rules including `svg-min-text`; `clean.html`: 0 violations).
- `node explorer/design/check-tokens.mjs explorer/design/wireframes`: **PASS** (16 files checked, 0 violations).
- `node explorer/design/check-tokens.mjs explorer/prototype`: **PASS** (10 files checked, 0 violations).

### 2.2 Asset Weight Budgets
- **Self-hosted WOFF2 fonts:** `62,016` bytes (`60.6 KB` total across Sora 600 and Source Sans 3 400/500/600, Latin subset) / `150 KB` budget. SIL OFL 1.1 licenses stored in `explorer/prototype/fonts/OFL-Sora.txt` and `explorer/prototype/fonts/OFL-SourceSans3.txt`.
- **JavaScript (gzipped per page):** Overview `7.0 KB` (`charts.js` + `overview.js`), Streaks `6.7 KB` (`charts.js` + `streaks.js`) / `120 KB` budget.
- **Total page weight excluding fonts:** Overview `58.0 KB`, Streaks `73.3 KB` / `400 KB` budget.

### 2.3 Contrast, Viewport, and Keyboard Audit
- **Method:** Programmatic headless Chrome (Chromium CDP) + manual visual inspection of all 8 rendered PNGs at `1440`, `768`, `390`, and `320` px (`python -m http.server` serving `explorer/`). (An `npx axe-core` run was not executed; contrast and keyboard operability were verified via computed-style checks, WCAG 2.2 AA contrast calculations in `direction.md`, and live DOM interaction tests.)
- **Results:**
  - `0` console errors and `0` failed network requests (`status >= 400`).
  - `Sora:600` and `Source Sans 3:400/500/600` confirmed loaded in `document.fonts` at every viewport.
  - `document.documentElement.scrollWidth <= window.innerWidth` (`overflow: false`) on both pages at `1440`, `768`, `390`, and `320` px.
  - Minimum rendered `<svg> <text>` computed `font-size`: `12px` at all four viewports; row labels `16px`.
  - All interactive controls (`nav-link`, `button`, `select`) measured `>= 44px` height (`smallTargets: []`).
  - Keyboard and filter checks passed: dataset/sample switches update data-driven `<h1>` headlines, `View as table` toggles accessible HTML tables, and `ArrowRight` on Streaks moves bar focus and updates the `#game-inspector` live region.

---

## 3. What Changed After Inspecting the Full-Size Screenshots

1. **768 px Overview annotation collision (`overview-768.png`):** The initial capture showed `"Clear gain from Elo"` crossing the `0.000` dashed vertical reference line because `xHi + 10` landed just left of `0.000` at tablet width. Fixed in `explorer/prototype/js/charts.js` by centering the annotation over the whisker (`(xLo + xHi) / 2`) and anchoring away from `xZero` when within `58px`.
2. **Mobile table clipping at 390 px and 320 px (`overview-390.png`, `overview-320.png`, `streaks-320.png`):** Initial mobile captures showed the rightmost columns (`Accuracy`, `Elo ordinal vs Elo only`, and `Longest losing run`) clipped inside `.table-wrap` with a horizontal scrollbar. Fixed by shortening mobile column headers (`Acc`, `Win`, `Unbeaten`, `Losing`), hiding the redundant `RPS` column below `640px` (`col-hide-mobile`), and allowing `.num` cells to wrap on mobile so both pages fit inside `320px` with zero table scrollbars.
3. **Favicon 404 cleanup:** Added `<link rel="icon" href="data:,">` to `overview.html` and `streaks.html` so headless Chrome logs `0` failed requests.

---

## 4. Three Weakest Things Still Visible

1. **Overview's secondary tables lose visual parity with the primary dot-and-interval chart on 320 px.** Dropping `RPS` via `col-hide-mobile` keeps the scoreboard readable without horizontal scrolling at `320px`, but it hides one of the three headline soccer metrics on small phones rather than reflowing each model into a compact two-line row.
2. **Streaks' 60-game bar strip relies on a single-pixel stroke for miss bars at 320 px.** Splitting into two 30-game rows keeps bar widths around `7px` at `320px`, yet the `1.5px` warm-ochre (`#B57114`) outline on white (`#FFFFFF`) has a `3.93:1` edge contrast that looks noticeably lighter than the solid cerulean (`#175C8C`, `7.13:1`) hit bars.
3. **Keyboard-only focus on Overview's dot-and-interval rows updates the inspector bar below the chart without surfacing a floating tooltip above the focused row.** Mouse hover shows both the floating tooltip and the inspector bar, whereas keyboard `Tab` focus updates only the inspector bar because `KeyboardEvent` carries no pointer coordinates.

---

## 5. What We Would Do With Another Day

1. Anchor keyboard-focus tooltips on Overview and Streaks to each SVG group's `getBoundingClientRect()` center so keyboard users see the exact same anchored tooltip as mouse users.
2. Build a responsive stacked card-row layout (`<dl>` or two-row `<tr>`) for the Overview scoreboard below `480px` so `RPS` remains visible on `320px` phones without horizontal scrolling.
3. Wire the remaining five routes (`Calibration`, `Teams`, `Matchup`, `Findings`, `Method`) to live JSON snapshots exported from `alttez/evaluation/` and `alttez/nba/`, and run `axe-core` in CI against every route.
