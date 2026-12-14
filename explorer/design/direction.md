# Design Direction: ALTTEZ Predictive Explorer

## 1. Concept

The ALTTEZ Predictive explorer is a public evaluation notebook built in the Heritage Digital visual system: deep plum ink (`#2B0D2E`) on warm cream paper (`#F9F6F0`), hairlines instead of boxes, tabular numerals on every ledger, and a single carmine focal mark (`#C52148`) reserved for the one verdict or run that matters on screen. Unlike the corporate marketing site, this is a data instrument: motion is strictly functional (filter and state transitions only, never decorative or looping), scrolljacking and ambient scenes are omitted, and the wordmark is plain Sora 600 text (`ALTTEZ Predictive`) until a corporate logo is ratified. Uncertainty intervals, sample counts, and negative findings sit at the same visual rank as headline accuracy so a skeptical reader can verify every claim in under sixty seconds.

---

## 2. Narrative Arc and Information Architecture

A visitor (hiring manager, ML engineer, or quant-curious reader) arrives on **Overview** and moves from verdict to audit to inspection to accountability:

1. **Overview** (`/`): States the two headline verdicts immediately ("The legacy soccer Poisson model lost to plain Elo" and "NBA Elo beats simpler baselines but does not beat the closing line"), backed by the real walk-forward scoreboards and the paired bootstrap dot-and-interval chart.
2. **Calibration** (`/calibration`): Answers whether predicted probabilities match observed frequencies across Home, Draw, and Away classes, showing both reliability curves and the number of matches in every bin.
3. **Streaks** (`/streaks`): Tests whether hot and cold runs are real skill or routine variance by placing the chronological hit/miss strip beside a chance-level null band derived from the model's own probabilities, plus team win/unbeaten/losing streaks.
4. **Teams** (`/teams`): Lets the visitor inspect individual team Elo trajectories via shared-scale small multiples, compare two teams side by side, and read recent five-game form.
5. **Matchup** (`/matchup`): Turns a team-vs-team selection (Home or Neutral venue) into a 1X2 natural-frequency forecast ("out of 100 similar games") with a 10x10 dot array and an interval-aware probability bar.
6. **Findings** (`/findings`): Records every negative result and fixed pipeline defect as an immutable ledger (what was claimed, what was measured, what changed).
7. **Method** (`/method`): Documents the walk-forward protocol, date-block bootstrap (2,000 resamples, seed 0), data licenses (`hoopR-nba-data` CC BY 4.0, `martj42/international_results` CC0), ESPN non-affiliation, reproduction CLI commands, and non-betting disclaimer.

The seven-route IA keeps each view focused on one verification question instead of crowding scoreboards, calibration curves, and calculators onto a single dashboard canvas.

---

## 3. Typography Scale and Rules

Two font families carry the entire interface, plus a system monospace stack restricted to CLI reproduction commands and environment variable names:

- **Display (`--font-display`):** `"Sora", "Sora Fallback", sans-serif` (weight `600` maximum; never `700` or `800`). Used for the wordmark, page verdict headlines, and section headings.
- **Body and UI (`--font-body`):** `"Source Sans 3", "Source Sans 3 Fallback", sans-serif` (weights `400`, `500`, `600`). Used for prose, tables, controls, axis ticks, direct chart labels, and annotations.
- **Code (`--font-mono`):** `ui-monospace, "Cascadia Mono", "Consolas", monospace`. Used only for CLI commands (`python scripts/nba_validate.py`) and flags (`ALTTEZ_SERVING_POLICY=off`).

Five discrete sizes (minimum 4 px step between adjacent sizes, no sizes within 2 px of each other):

| Token | Size | Line Height | Tracking | Role |
| --- | --- | --- | --- | --- |
| `--text-xs` | `12px` (`0.75rem`) | `1.4` | `0` | Axis tick labels, chart source footnotes, table metadata |
| `--text-sm` | `16px` (`1rem`) | `1.55` | `0` | Body prose, UI controls, table cells, direct chart labels, annotations |
| `--text-md` | `20px` (`1.25rem`) | `1.3` | `0` | Chart claim titles, lead sentences, mobile section headings |
| `--text-lg` | `28px` (`1.75rem`) | `1.2` | `0` | Desktop section headings, key metric readouts, mobile page verdicts |
| `--text-xl` | `40px` (`2.5rem`) | `1.1` | `-0.01em` | Desktop page verdict headline only |

Rules:
- All numeric tables, scoreboards, bootstrap intervals, and axis tick numerals use `font-variant-numeric: tabular-nums`.
- Text is always left-aligned. Prose width is capped at `65ch` (`--measure-prose`).
- Uppercase labels are avoided in running UI; if a compact table header or scope tag is used, it stays sentence case.

---

## 4. Spacing, Radii, Greys, and Borders

- **Spacing scale (9 steps):** `4px` (`--space-1`), `8px` (`--space-2`), `12px` (`--space-3`), `16px` (`--space-4`), `24px` (`--space-5`), `32px` (`--space-6`), `48px` (`--space-7`), `64px` (`--space-8`), `96px` (`--space-9`).
- **Radii (3 values, maximum 4 px):** `0px` (`--radius-none`, primary layout edges, table rules, buttons), `2px` (`--radius-sm`, bar marks and focus outlines), `4px` (`--radius-md`, inputs and tooltips). Fully round pills and 12-24 px cards are banned.
- **Three greys + one border:**
  - `--color-grey-strong: #5B4C5D` (secondary body text, axis titles, footnotes)
  - `--color-grey-mid: #847586` (structural ticks, baseline marks, uncertainty whiskers, input borders)
  - `--color-grey-soft: #EAE3DA` (null-band envelope fill, subtle alternating row tint)
  - `--color-border: #D8CFD7` (1 px hairline dividers)
- **Elevation:** Hairlines by default (`--shadow-none`). Only floating hover/focus tooltips use `--shadow-tooltip: 0 2px 6px rgba(43, 13, 46, 0.12)`.

---

## 5. Proposed Data Palette, Contrast Matrix, and CVD Audit

The corporate brand ratifies cream (`#F9F6F0`), plum (`#2B0D2E`), and carmine (`#C52148`). To encode statistical comparisons without expanding the palette unnecessarily, this proposal adds **only two new hues**: deep Cerulean (`#175C8C`) for market/hit marks and warm Ochre (`#B57114`) for miss marks. All other data roles reuse the ratified brand tokens and the three calibrated greys.

### 5.1 WCAG 2.2 AA Contrast Matrix

| Token | Hex | Role | vs `#F9F6F0` (Canvas) | vs `#FFFFFF` (Surface) | vs `#EAE3DA` (Null Band) | Usage Rule |
| --- | --- | --- | --- | --- | --- | --- |
| `--color-ink` / `--data-model` | `#2B0D2E` | Primary text, active model mark | `16.23:1` | `17.50:1` | `13.75:1` | All text sizes, solid data marks |
| `--color-accent` / `--data-accent` | `#C52148` | Single focal verdict per screen | `5.28:1` | `5.70:1` | `4.48:1` | >= 4.5:1 on canvas/surface; single highlight only |
| `--color-on-accent` | `#FFFFFF` | Text on carmine button/badge | `1.08:1` | `1.00:1` | `1.27:1` | `5.70:1` on `#C52148` |
| `--color-grey-strong` | `#5B4C5D` | Secondary text, baseline labels | `7.38:1` | `7.96:1` | `6.26:1` | All text sizes (AAA on canvas) |
| `--data-market` / `--data-hit` | `#175C8C` | NBA market line, hit bars | `6.61:1` | `7.13:1` | `5.60:1` | All text sizes and graphic marks |
| `--color-grey-mid` / `--data-baseline` / `--data-uncertainty` | `#847586` | Baseline marks, 95% whiskers, ticks | `4.00:1` | `4.31:1` | `3.39:1` | >= 3:1 non-text graphic marks only; pair labels in `--color-grey-strong` |
| `--data-miss` | `#B57114` | Miss bars on Streaks | `3.65:1` | `3.93:1` | `3.09:1` | >= 3:1 non-text graphic marks only; never small text |
| `--color-grey-soft` / `--data-null-band` | `#EAE3DA` | Chance null-band fill | `1.18:1` | `1.27:1` | `1.00:1` | Background envelope bounded by `--color-grey-mid` dashed rules |
| `--color-border` | `#D8CFD7` | 1 px hairline dividers | `1.41:1` | `1.52:1` | `1.19:1` | Structural dividers only |

### 5.2 Color-Vision-Deficiency (CVD) Separation and Non-Color Redundancy

Pairwise perceptual distances computed in OKLab using Machado (2009) linear-RGB severity-1.0 simulation matrices (`Protanopia`, `Deuteranopia`, `Tritanopia`). A distance above `0.10` is clearly separable at mark scale; pairs below `0.15` are additionally separated by distinct geometry, orientation, or stroke pattern so meaning never relies on color alone.

| Pair That Must Be Told Apart | Normal `dE` | Protan `dE` | Deutan `dE` | Tritan `dE` | Redundant Non-Color Encoding |
| --- | --- | --- | --- | --- | --- |
| `model` (`#2B0D2E`) vs `baseline` (`#847586`) | `0.360` | `0.371` | `0.358` | `0.357` | Filled circle / solid 2.5 px line vs hollow circle / dashed 1.5 px line |
| `model` (`#2B0D2E`) vs `market` (`#175C8C`) | `0.260` | `0.279` | `0.232` | `0.275` | Filled circle / solid line vs diamond mark / dash-dot line |
| `baseline` (`#847586`) vs `market` (`#175C8C`) | `0.159` | `0.111` | `0.157` | `0.148` | Hollow circle vs filled diamond + direct row/line label |
| `model` (`#2B0D2E`) vs `accent` (`#C52148`) | `0.351` | `0.238` | `0.344` | `0.380` | Standard mark vs ringed/annotated focal verdict |
| `market` (`#175C8C`) vs `accent` (`#C52148`) | `0.285` | `0.110` | `0.195` | `0.317` | Diamond vs circle + direct label |
| `hit` (`#175C8C`) vs `miss` (`#B57114`) | `0.275` | `0.216` | `0.278` | `0.254` | Upward solid bar above baseline vs downward outlined bar below baseline |
| `hit` (`#175C8C`) vs `accent` (`#C52148`) | `0.285` | `0.110` | `0.195` | `0.317` | Individual game bars vs single bracketed longest-run span |
| `miss` (`#B57114`) vs `accent` (`#C52148`) | `0.171` | `0.167` | `0.088` | `0.110` | Downward outlined bar vs bracketed run callout (never adjacent without stroke difference) |
| `hit` (`#175C8C`) vs `null-band` (`#EAE3DA`) | `0.475` | `0.442` | `0.487` | `0.458` | Solid dark bars over soft cream envelope |
| `miss` (`#B57114`) vs `null-band` (`#EAE3DA`) | `0.331` | `0.364` | `0.320` | `0.327` | Outlined ochre bars below centerline vs soft cream envelope |
| `model` (`#2B0D2E`) vs `uncertainty` (`#847586`) | `0.360` | `0.371` | `0.358` | `0.357` | 8 px solid point mark vs 2 px horizontal whisker with 6 px end caps |

---

## 6. Chart Grammar

### 6.1 Dot-and-Interval Plot (Overview)
- **Layout:** Horizontal rows, one per model-vs-baseline comparison. Left column carries the comparison name; right column carries the exact tabular point estimate and 95% interval (for example, `-0.0728 [-0.0836, -0.0623]`).
- **Scales and Rules:** Shared signed metric-difference X-axis (`Brier` or `Log loss`, negative = first model better). Vertical 1.5 px rule at `0.000` labelled `No difference (0.000)` at top.
- **Marks:** 2 px horizontal whisker (`--data-uncertainty`) with 8 px vertical end caps spanning `[lower, upper]`. Point estimate at the mean: filled `--data-model` circle when the interval excludes 0; filled `--data-accent` circle for the single highlighted verdict row; hollow circle (`--color-surface` fill, 2 px `--data-baseline` stroke) when the interval crosses 0.
- **Annotation & A11y:** At most one annotation pointing to the primary finding. Paired with a semantic `<table>` or accessible toggleable table view.

### 6.2 Reliability Diagram (Calibration)
- **Layout:** Square 1:1 plot area (`0.0` to `1.0` predicted vs observed), faceted across outcome classes (`Home`, `Draw`, `Away`) for Soccer or across models for NBA.
- **Scales and Rules:** 45-degree dashed diagonal (`--color-grey-mid`) representing perfect calibration, surrounded by a soft `--color-grey-soft` consistency band.
- **Marks:** Series lines rendered with distinct stroke and point geometry (`--data-model` solid line + filled circles for Elo ordinal; `--data-baseline` dashed line + hollow circles for Poisson raw; `--data-market` dash-dot line + diamonds for NBA market). Direct labels placed beside each curve end.
- **Aligned Bin Histogram:** Immediately below each reliability panel on the same X-axis, a 40 px tall bar strip in `--color-grey-mid` shows the match count per probability bin so sparse tail bins cannot be mistaken for systematic bias.
- **Annotation:** Single carmine callout on the Draw panel highlighting the flat Poisson curve (`0.44 predicted -> 29% observed; 0.53 -> 23%`).

### 6.3 Hit-and-Miss Strip with Null Band (Streaks)
- **Top Strip (Chronological Games):** Horizontal centerline (`0`) across a rolling window of games (e.g., 80 games). Each hit draws an upward solid bar in `--data-hit` (`#175C8C`) whose height scales with predicted confidence; each miss draws a downward outlined bar in `--data-miss` (`#B57114`). The single longest consecutive hit run is bracketed above in `--data-accent` (`#C52148`) with its exact length (`9 hits`).
- **Bottom Strip (Observed vs Null Band):** Horizontal run-length axis comparing the observed longest hit streak and longest miss streak (solid plum/carmine marker) against the 5th-95th percentile null band (`--data-null-band` fill bounded by `--color-grey-mid` dashed rules) simulated from the model's own predicted probabilities.
- **Team Runs Table:** Compact tabular-numeral table listing longest win, unbeaten, and losing runs per team.

### 6.4 Elo Small Multiples (Teams)
- **Grid:** 4 columns on 1440 px, 2 columns on 768 px, 1 column stacked on 390/320 px.
- **Shared Scale:** Identical Y-axis Elo bounds across all panels in a sport (e.g., `1400` to `2100` for international football; `1250` to `1800` for NBA) with a thin hairline at `1500` mean.
- **Marks:** 2 px `--data-model` trajectory line; if a second comparison team is selected, it overlays as a 1.5 px dashed `--data-baseline` trace. Right edge prints the current Elo rating directly beside the endpoint in tabular numerals.
- **Form Strip:** Beneath each panel title, a 5-game form strip encodes recent results as `W / D / L` (or `W / L`) letter blocks with top-aligned ticks.

### 6.5 1X2 Frequency Display (Matchup)
- **Controls:** Two team selectors and a two-option venue toggle (`Home` / `Neutral`) with minimum `44px` height and `2px` focus rings.
- **Natural Frequency Summary:** Declarative sentence in `--text-md`: `"In 100 similar matches: 48 Home wins, 22 Draws, 30 Away wins."`
- **10x10 Grouped Dot Array:** 100 discrete dots arranged in 10 columns of 10, grouped contiguously by outcome (Home first, Draw second, Away third). Each outcome has both a distinct color and a distinct glyph/fill (filled plum circle for Home, ringed hollow circle for Draw, diamond/square for Away; single carmine highlight on the favored outcome).
- **Interval-Aware Bar:** Directly beneath the dot array, a horizontal 100% stacked bar with a thin `--data-uncertainty` whisker at each boundary showing sensitivity to Elo rating uncertainty.

---

## 7. Motion Rules

- **Functional only:** Transitions apply solely to filter switches, sport toggles, tab/route changes, and tooltip reveal/dismiss.
- **Timing:** `--duration-fast: 150ms` for hover/focus highlights; `--duration-base: 220ms` for panel or state updates; `--ease-standard: cubic-bezier(0.16, 1, 0.3, 1)`.
- **Allowed properties:** `opacity` and `transform` (plus `background-color` / `border-color` on interactive controls).
- **Prohibited:** Looping animations, shimmer skeletons, counting-up numbers, typewriter text, pulsing dots, scroll-linked parallax, or hiding content until JS runs.
- **Reduced motion:** `@media (prefers-reduced-motion: reduce)` sets `--duration-fast` and `--duration-base` to `0ms`.

---

## 8. Responsive Rules (320, 390, 768, 1440 px)

| Breakpoint | Grid | Outer Margin | Navigation | Typography Adjustment | Chart & Table Behavior |
| --- | --- | --- | --- | --- | --- |
| `1440px` (Desktop) | 12 cols, max `1200px` | `48px` (`--space-7`) | Single-row horizontal bar: wordmark left, 7 links right | `--text-xl` (`40px`) verdict, `--text-lg` (`28px`) sections | Side-by-side scoreboard + dot-interval plot; 4-col small multiples |
| `768px` (Tablet) | 8 cols | `32px` (`--space-6`) | Single-row horizontal bar, compact link gap (`16px`) | `--text-xl` (`40px`) verdict, `--text-lg` (`28px`) sections | Scoreboard stacks above dot-interval plot; 2-col small multiples |
| `390px` (Mobile) | 4 cols | `16px` (`--space-4`) | Wordmark on top row; wrapping 2-row link strip (`44px` target height) | `--text-lg` (`28px`) verdict, `--text-md` (`20px`) sections | Full-width stacked charts; tables use compact 3-col layout or clean row-per-model blocks |
| `320px` (Min Reflow) | 4 cols | `16px` (`--space-4`) | Wrapping link strip, zero horizontal page overflow | `--text-lg` (`28px`) verdict, `--text-md` (`20px`) sections | Zero horizontal page scroll; 10x10 dot array scales cleanly inside `288px` inner width |

---

## 9. Ten Sample Strings (Voice Check)

1. `The legacy soccer Poisson model lost to plain Elo across 7 of 8 test years.`
2. `Elo ordinal cuts soccer Brier error by 0.0728 [-0.0836, -0.0623] on held-out 2023 to 2025 matches.`
3. `NBA Elo beats simpler baselines, but does not beat the closing line in any test season.`
4. `When a market line exists, the served NBA blend reproduces the closing line within noise (+0.0004 Brier).`
5. `Poisson over-predicts draws: matches given a 0.53 draw chance drew only 23% of the time.`
6. `A nine-game hit streak sits inside the 5th to 95th percentile null band for a 65% model.`
7. `Sample data for design review only; real per-game snapshot is not wired in this prototype.`
8. `In 100 similar matches at a neutral venue: 48 Home wins, 22 Draws, 30 Away wins.`
9. `218 of 7,829 soccer fixtures are excluded because a team had fewer than 5 matches in 4 years.`
10. `ALTTEZ Predictive reports statistical probabilities for research; this is not betting or financial advice.`
