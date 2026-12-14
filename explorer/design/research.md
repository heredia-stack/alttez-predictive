# Design Research: Probabilistic Forecast & Evaluation Displays

This document surveys 14 primary references across data journalism, statistical graphics, human-computer interaction, meteorology, medical risk communication, and cartography. Every reference is paraphrased, with no direct quotations, and evaluated for what fits ALTTEZ Predictive and what must be left out.

---

## Reference Survey

### 1. Datawrapper: Text in Data Visualizations
- **URL:** `https://www.datawrapper.de/blog/text-in-data-visualizations`
- **What it does well:** Treats typography inside a chart as part of the reading path rather than decorative chrome. Establishes a clear hierarchy from a claim-based title down to a descriptive subtitle, direct mark labels, and muted source notes, while keeping paragraphs left-aligned so the eye tracks a steady vertical edge.
- **What we take:** Every chart opens with a declarative sentence stating the finding, followed by a compact scope line (sample size, years, metric) and left-aligned prose. No centered headings or centered multi-line captions.
- **What we reject:** Multi-color inline title highlighting where every series name is painted in a different saturated hue; in our palette, carmine appears at most once per screen so series encoding stays calm and readable.

### 2. Datawrapper Academy: How to Create Text Annotations
- **URL:** `https://www.datawrapper.de/academy/how-to-create-text-annotations`
- **What it does well:** Distinguishes between region notes without pointers and point callouts with subtle leader lines, and shows how placing one short explanation right next to an anomaly saves the reader from hunting through paragraphs below the figure.
- **What we take:** At most one annotation per chart, positioned next to the single feature the reader needs to notice (for example, the flat Poisson draw curve or the NBA market-blend overlap near zero).
- **What we reject:** Multiple competing callout boxes scattered over the plot area, which turn a verification chart into a crowded slide.

### 3. EU Data Visualisation Guide: Direct Labelling
- **URL:** `https://data.europa.eu/apps/data-visualisation-guide/direct-labelling`
- **What it does well:** Explains why detached color legends force constant back-and-forth eye travel and fail when printed in greyscale or viewed with color-vision deficiency. Recommends placing category names directly beside lines, bars, or endpoints.
- **What we take:** Zero detached legends on line, dot-and-interval, and calibration charts. Every series is labelled directly at its line end or beside its row, and every series also carries a distinct stroke pattern or marker geometry.
- **What we reject:** Automatic label placement that risks collisions on dense mobile viewports; on 320 px and 390 px screens, labels stack cleanly above or beside endpoints with fixed offsets.

### 4. Observable Plot Documentation
- **URL:** `https://observablehq.github.io/plot/`
- **What it does well:** Grounds web charts in a composable grammar of marks, scales, facets, and pointer-driven tips, making small multiples (`fx`, `fy`) and clean baseline rules (`ruleX`, `ruleY`) first-class primitives rather than custom hacks.
- **What we take:** The layered mark grammar (reference rule, interval whisker, point estimate, direct text mark, and keyboard/pointer tip) as our structural blueprint for both Stage 1 wireframes and Stage 2 interactive charts.
- **What we reject:** Default Observable Plot categorical color schemes and heavy frame boxes around every facet; we substitute our Heritage Digital cream-and-plum tokens and thin bottom/left hairlines.

### 5. Yang et al. (CHI 2024): In Dice We Trust, Uncertainty Displays for Maintaining Trust in Forecasts Over Time
- **URL:** `https://dl.acm.org/doi/10.1145/3613904.3642371`
- **What it does well:** Tests how repeated exposure to probabilistic forecasts and occasional upsets affects reader trust over time. Demonstrates that pairing plain-language text summaries with quantile dotplots preserves trust better than bare percentages or abstract density curves because discrete countable units match intuitive frequency reasoning.
- **What we take:** On the Matchup calculator, we pair a natural-frequency sentence ("In 100 similar matches: 48 Home wins, 22 Draws, 30 Away wins") with a 10x10 countable dot array alongside the interval-aware probability bar.
- **What we reject:** Post-hoc subjective probability correction widgets or animated die-roll simulations, which added complexity without improving calibrated trust in the study.

### 6. MU Collective (Northwestern, 2024): The Backstory to Swaying the Public
- **URL:** `https://mucollective.northwestern.edu/files/2024-backstory.pdf`
- **What it does well:** Documents the iterative design and formative testing of election forecast graphics, exposing how subtle encoding choices (such as sharp threshold cutoffs or dramatic color saturation) alter emotional response and bias readers toward seeing certainty where none exists.
- **What we take:** Neutral, restrained visual framing where "no measurable difference" (a paired bootstrap interval crossing zero) looks visibly distinct and calm rather than styled like a win or a failure.
- **What we reject:** Gamified animations, partisan-coded red/blue drama, and continuous animated outcomes that distract from the underlying sample size and interval width.

### 7. Diakopoulos (Columbia Journalism Review / Tow Center): Predictive Journalism
- **URL:** `https://www.cjr.org/tow_center_reports/predictive-journalism-on-the-role-of-computational-prospection-in-news-media.php`
- **What it does well:** Articulates standards for responsible public forecasting: disclosing model inputs, explaining what the model cannot see, stating when a model should abstain, and exposing historical accuracy rather than hiding behind single-game predictions.
- **What we take:** Explicit disclosure of support-gate abstentions (the 218 soccer matches excluded from the 7,829 test fixtures), explicit fallback flags when Elo is missing, and a dedicated Findings ledger that keeps negative results and fixed defects in plain sight.
- **What we reject:** Framing predictive output as editorial authority or betting edge; our voice remains strictly statistical and explicitly non-advisory.

### 8. Our World in Data: Grapher Chart Conventions
- **URL:** `https://ourworldindata.org/grapher`
- **What it does well:** Enforces a predictable vertical anatomy across thousands of public charts: claim title, scope subtitle, clean controls above the canvas, thin horizontal gridlines only, horizontal text everywhere, and explicit source attribution plus reproduction metadata in the footer.
- **What we take:** The consistent header-controls-canvas-footer stack, horizontal-only axis labels, and footer attribution naming exact data sources (`hoopR-nba-data` CC BY 4.0, `martj42/international_results` CC0) and reproduction commands.
- **What we reject:** Dense multi-tab chrome inside the chart footer (download/share/embed button rows) that competes with the primary data on small screens.

### 9. Archived FiveThirtyEight NBA and Global Club Soccer (SPI) Forecasts
- **URL:** `https://github.com/fivethirtyeight/data`
- **What it does well:** Set the benchmark for scannable sports probability tables: sticky team identifiers, logical column grouping (rating vs outcome probabilities), inline horizontal probability bars inside cells, and sortable views that let readers jump from league overview to team Elo history.
- **What we take:** Tabular numeral alignment across all model scoreboards, compact inline bar proportions where helpful, and the two-step flow from league/sport scoreboard to individual team rating trajectories.
- **What we reject:** Team logo badges, rainbow heat-filled table cells, and playoff-championship milestone columns that assume a tournament narrative instead of model validation.

### 10. Edward Tufte: Small Multiples and Sparklines
- **URL:** `https://www.edwardtufte.com/notebook/sparklines-theory-and-practice/`
- **What it does well:** Shows how repeating a single compact coordinate frame across entities (small multiples) lets the eye compare trajectories instantly without holding scales in memory, and how word-sized sparklines embed trend context directly inside tables.
- **What we take:** Shared-scale Elo small multiples on the Teams page (identical Y-axis bounds across panels, 1500 baseline hairline, end-of-line numeric label) and compact W/D/L or W/L form strips inside team rows.
- **What we reject:** Unlabelled microscopic sparklines with no reference scale or axis bounds, which look tidy but prevent honest magnitude comparison.

### 11. Weather and Flood Uncertainty: Ruginski et al. (2016) and Padilla, Creem-Regehr & Thompson (2020)
- **URL:** `https://doi.org/10.1037/xap0000245`
- **What it does well:** Proves that NOAA's solid "cone of uncertainty" induces a false cliff effect: readers treat locations inside the polygon as uniformly at risk and locations outside as safe, while fixating on the central deterministic line. Replacing solid polygons with discrete ensemble marks or graded uncertainty cues reduces this binary illusion.
- **What we take:** Never draw hard filled boxes around confidence intervals that imply a sharp boundary at 95%. Use thin whiskers with clean caps for paired bootstrap intervals, and represent the "null band" on Streaks as a soft background envelope bounded by dashed chance limits rather than a solid block.
- **What we reject:** Spaghetti-plot overplotting of dozens of faint simulated trajectories on a single chart, which becomes unreadable on 390 px mobile screens.

### 12. Medical Risk Communication: Spiegelhalter (2017), Gigerenzer, and Winton Centre Natural Frequencies
- **URL:** `https://doi.org/10.1146/annurev-statistics-010814-020148`
- **What it does well:** Demonstrates across clinical trials and screening studies that percentages and relative risk ratios trigger denominator neglect, whereas natural frequencies ("48 out of 100") and grouped 100-unit icon arrays keep the base rate visible and improve comprehension across numeracy levels.
- **What we take:** Fixed denominator of 100 across the Matchup 1X2 calculator, grouped (not scattered) 10x10 dot arrays so readers can compare Home, Draw, and Away shares by area and count, and absolute metric differences (model minus baseline Brier/log loss) rather than relative percentage improvements.
- **What we reject:** Human-silhouette pictograms that suggest clinical or demographic counts rather than repeated match simulations.

### 13. Cartography and CVD-Safe Palettes: Cynthia Brewer (ColorBrewer2) and Paul Tol (SRON)
- **URL:** `https://personal.sron.nl/~pault/`
- **What it does well:** Separates palettes strictly by data structure (sequential, diverging, qualitative) and provides mathematically verified palettes that preserve luminance and hue separation under protanopia, deuteranopia, and tritanopia.
- **What we take:** Keeping our data palette strictly minimal (two new hues, deep cerulean `#175C8C` and warm ochre `#B57114`, paired with ratified plum `#2B0D2E`, carmine `#C52148`, and calibrated neutrals) and testing every required pair under Machado CVD simulation plus redundant non-color encodings.
- **What we reject:** Using saturated green-versus-red pairs for hits and misses, which collapse under deuteranopia and protanopia and conflict with our carmine single-accent rule.

### 14. Calibration Diagnostics: Dimitriadis, Gneiting & Jordan (PNAS 2021), CORP Reliability Diagrams
- **URL:** `https://doi.org/10.1073/pnas.2016191118`
- **What it does well:** Exposes how arbitrary probability binning can distort calibration plots and introduces consistency bands around the diagonal plus explicit sample-size visibility so readers can tell real miscalibration from small-sample noise.
- **What we take:** Pairing every reliability curve with a shaded consistency band around the 45-degree diagonal and an aligned bottom histogram of game counts per probability bin, so empty or sparse tail bins never masquerade as model failure.
- **What we reject:** Plotting unannotated reliability curves without bin counts or diagonal reference bands.

---

## One-Page Summary: Five Decisions the Research Changed

1. **Natural frequencies and grouped 100-dot arrays replace bare percentages on Matchup.**
   Combining Yang et al. (CHI 2024) and Spiegelhalter/Gigerenzer (2017) changed the Matchup 1X2 calculator from three isolated percentage readouts into a plain-language frequency sentence ("In 100 similar matches: 48 Home wins, 22 Draws, 30 Away wins") backed by a grouped 10x10 dot array and an interval-aware stacked bar. Keeping the denominator fixed at 100 prevents denominator neglect and preserves trust when an underdog wins.

2. **Hollow marks and capped whiskers replace filled interval bars on Overview.**
   Padilla et al. (2020) and the MU Collective chronicle (2024) showed that solid polygons create a cliff effect and encourage binary thinking. On the Overview paired-difference chart, every comparison uses a thin 95% bootstrap whisker anchored to a 0.000 vertical rule. Comparisons whose interval crosses zero (such as `Elo + market blend vs market close`, Brier `+0.0004 [-0.0000, +0.0008]`) render as hollow grey circles so "no measurable difference" reads immediately without needing a footnote.

3. **Consistency bands and aligned bin-count bars accompany every Calibration curve.**
   Dimitriadis et al. (2021) demonstrated that reliability curves without sample counts or consistency envelopes invite misreading of sparse probability bins. Each outcome-class reliability diagram (Home, Draw, Away) now includes a diagonal identity line, a grey consistency band, and a synchronized bottom bar strip showing how many matches fell in each probability bin, paired with one annotation pointing out the flat Poisson draw curve.

4. **Direct labels, claim titles, and a single chart annotation replace legends and centered headers.**
   Following Datawrapper, the EU Data Visualisation Guide, and Our World in Data, we removed all detached legend boxes and centered chart titles. Every chart opens with a left-aligned sentence stating the verdict, labels its curves or rows directly on the canvas, and uses at most one annotation to highlight the decisive empirical point.

5. **A two-hue CVD-safe expansion with shape/direction redundancy replaces red-green encodings.**
   Paul Tol's SRON methodology and ColorBrewer principles led us to reject green-vs-red for `hit` vs `miss` (which breaks under protanopia/deuteranopia and competes with ALTTEZ carmine). Instead, we propose only two new hues on top of the ratified Heritage Digital ink and cream: deep Cerulean (`#175C8C`) for `market` and `hit`, and warm Ochre (`#B57114`) for `miss`. Every encoding also carries a non-color channel: upward solid bars vs downward outlined bars on Streaks, filled vs hollow vs diamond marks on Overview, and distinct dot glyphs on Matchup.
