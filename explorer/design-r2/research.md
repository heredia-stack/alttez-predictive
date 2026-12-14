# Design Research: ALTTEZ Predictive Explorer Round 2

This research document studies the three operator references (measured live in Chromium at 1440x900) alongside ten external references outside sports and statistical dashboards. It closes with concrete rules derived from those studies and maps each rule to Directions A (Broadcast), B (Data Poster), and C (ALTTEZ Brand Expressive).

---

## Part 1: Study of the Three Operator References

### 1. Coca-Cola Colombia (`https://www.coca-cola.com/co/es`)
- **Live measurements (1440x900):**
  - Background ground: `rgb(238, 238, 238)` (`#EEEEEE`), header height `80px`, hero slide container `1252px x 591px` (`border-radius: 0px` on panel track, rounded image/card edges inside).
  - Type scale (`TCCC-UnityText`, `Noto-latin`): `h1` `38px` (`line-height: 48px`, `font-weight: 700`, `letter-spacing: -1.5px`), `h2` `32px` (`line-height: 40px`, `letter-spacing: -1.5px`), `h3` `24px` (`line-height: 32px`, `letter-spacing: -1.5px`), promo `h3` `32px` (`line-height: 40px`).
  - Motion timing: `0.2s ease-out` for `rotate`, `scale`, `height`, and `translate`; `0.3s ease-in-out` for `opacity`, `color`, `translate`, and `rotate`; `0.4s` for opacity crossfades.
- **What makes it feel designed:**
  - Unapologetic color blocking: the hero splits 50/50 into a deep saturated crimson field on the left and full-bleed imagery on the right, framed by peeking adjacent slides on the left and right edges to signal horizontal continuity.
  - Calm `#EEEEEE` neutral canvas makes every saturated color block and high-contrast black pill CTA (`Registrate`) pop without heavy drop shadows.
- **What we take:** Full-bleed color-blocked hero composition, crisp 50/50 asymmetric staging, and calm neutral ground that lets one saturated brand field command attention (informs C and A).
- **What we reject:** Pill-shaped CTA buttons, stock lifestyle photography, and tight `-1.5px` negative tracking on display headings (which violates ALTTEZ `DESIGN.md` tracking rules for Direction C).

### 2. Apple Store (`https://www.apple.com/store`)
- **Live measurements (1440x900):**
  - Ground: `rgb(245, 245, 247)` (`#F5F5F7`), primary ink `rgb(29, 29, 31)` (`#1D1D1F`), seasonal burgundy accent `rgb(129, 8, 49)` (`#810831`), muted secondary ink `rgb(110, 110, 115)` (`#6E6E73`).
  - Type scale (`SF Pro Display` / `SF Pro Text`): `h1` `80px` (`line-height: 84px`, `font-weight: 600`, `letter-spacing: -1.2px`); shelf `h2` `28px` (`line-height: 32px`, `font-weight: 600`, `letter-spacing: 0.196px`) pairing burgundy lead-in (`The latest.`) with muted grey continuation (`Wonderful and colorful choices.`); micro labels `12px` (`line-height: 16px`, `letter-spacing: -0.12px`).
  - Card geometry & motion: `400px x 500px` tiles with `border-radius: 28px`, subtle directional shadow `rgba(0, 0, 0, 0.08) 2px 4px 12px 0px`, and signature deceleration `transition: box-shadow 0.3s cubic-bezier(0, 0, 0.5, 1), transform 0.3s cubic-bezier(0, 0, 0.5, 1)`. Nav transitions run `0.32s cubic-bezier(0.4, 0, 0.6, 1)` with `80ms` (`0.08s`, `0.16s`, `0.20s`) stagger steps.
- **What makes it feel designed:**
  - Extreme scale contrast (`80px` H1 down to `12px` micro eyebrows) and two-tone lead-in headings that separate claim from context in a single line.
  - Controlled deceleration (`cubic-bezier(0, 0, 0.5, 1)`) with zero bounce and `44px` minimum interactive hit targets across navigation.
- **What we take:** Display-to-micro scale contrast, two-tone lead-in headings, `80ms` stagger cadence, and controlled deceleration curves (informs A, B, and C).
- **What we reject:** Repeating horizontal product-shelf cards for statistical evidence, and `28px` rounded-card carousels where direct charts belong.

### 3. Google Antigravity (`https://antigravity.google/`)
- **Live measurements (1440x900):**
  - Ink `rgb(18, 19, 23)` (`#121317`), muted `rgb(69, 71, 77)` (`#45474D`), sticky header `92px` tall, full-viewport `900px` welcome section backed by a `1799px x 1124px` generative `<canvas>` particle field.
  - Type scale (`Google Sans Flex`): `h1` `80px` (`line-height: 88px`, `font-weight: 450`, `letter-spacing: normal`); `h2` `42px` (`line-height: 43.68px`, `font-weight: 450`, `letter-spacing: -0.73px`); subheads `24px` (`font-weight: 500`); body `14.5px` (`line-height: 21.02px`, `letter-spacing: 0.16px`).
  - Vertical rhythm & contrast: `120px` top/bottom section padding (`120px 0px 88px`, `120px 0px`, `72px 0px 120px`) followed by a full-width dark cinema stage (`900px+`) below the fold.
  - Motion & transitions: View Transitions API (`::view-transition-group`), snappy `0.12s` to `0.15s ease-out` controls, and calibrated exponential/quartic/quintic easing curves (`cubic-bezier(0.165, 0.84, 0.44, 1)`, `cubic-bezier(0.23, 1, 0.32, 1)`, `cubic-bezier(0.19, 1, 0.22, 1)`, `cubic-bezier(0.77, 0, 0.175, 1)`).
- **What makes it feel designed:**
  - Proves giant `80px+` typography does not need `800` weight or crushed tracking: `font-weight: 450` with generous `1.1` leading reads as confident and modern.
  - Uses a real-time `<canvas>` visual field as spatial framing rather than stock imagery, and shifts decisively from bright daylight canvas to high-contrast dark stage on scroll.
- **What we take:** Medium-weight giant display typography, high-DPI generative `<canvas>` driven by real match data (Direction B), generous `96px-120px` vertical breathing room, and crisp `150ms` UI micro-transitions.
- **What we reject:** Decorative floating particles disconnected from underlying data, pill nav buttons, and `rgba(255, 255, 255, 0.85)` blurred header bars (`backdrop-filter` is banned).

### Hypothesis Check
The operator's hypothesis holds and sharpens with one addition: all three references establish identity before a user reads the wordmark through **color commitment** (Coca-Cola crimson, Apple `#F5F5F7` + seasonal burgundy, Antigravity stark `#121317` + canvas), **calibrated scale jumps** (`>= 4x` ratio between hero display and body), and **non-generic easing**. None relies on thin-bordered boxes stacked in equal grids.

---

## Part 2: Ten Further References Outside Sports and Data

1. **Teenage Engineering (`https://teenage.engineering/`)**
   - *Design craft:* Industrial hardware precision translated to web grids: monospaced technical callouts, high-contrast orange/yellow/grey instrument panels, exposed coordinate ticks, and zero decorative fluff.
   - *Take:* Exposed telemetry ticks, mechanical grid discipline, and functional color coding on controls (informs A).
   - *Reject:* Tiny `10px` hardware micro-labels that fail our `12px` floor.

2. **Stripe Press (`https://press.stripe.com/`)**
   - *Design craft:* Rich, tactile book-plate color palettes, editorial serif headlines paired with crisp sans/mono metadata, and generous margins that treat digital essays as enduring print artifacts.
   - *Take:* Archival paper ground (`#F7F4EC`), serif authority for statistical theses, and colophon-style attribution footers (informs B).
   - *Reject:* Interactive 3D book-cover rotations unrelated to data comprehension.

3. **Polestar (`https://www.polestar.com/`)**
   - *Design craft:* Scandinavian architectural restraint: crisp asymmetric two-column splits, stark black/white/amber contrast, and technical specification lines that read like engineering drawings.
   - *Take:* Asymmetric column proportions and strict specification callouts without rounded-card wrappers (informs A and C).
   - *Reject:* Ultra-low-contrast light grey text on off-white backgrounds.

4. **Aesop (`https://www.aesop.com/`)**
   - *Design craft:* Warm tonal layering, disciplined vertical rhythm, and unhurried editorial pacing where generous negative space creates calm authority.
   - *Take:* Warm paper-to-stone surface alternation between chapters instead of card borders (informs B).
   - *Reject:* Ultra-slow fade-ins that delay content readability.

5. **The New York Times Visual Investigations (`https://www.nytimes.com/spotlight/visual-investigations`)**
   - *Design craft:* Scrollytelling where full-bleed evidence frames lock beside concise narrative paragraphs; every scroll step answers one empirical question.
   - *Take:* Full-viewport chapter staging where a single visualization transforms as the reader advances (informs B).
   - *Reject:* Multi-megabyte video embeds that break our `2.5 MB` page weight budget.

6. **Studio Dumbar / DEMO (`https://studiodumbar.com/`)**
   - *Design craft:* Kinetic poster typography where scale, weight contrast, and tight rhythmic blocks turn letters and numbers into the primary visual architecture.
   - *Take:* Making the headline metric (`-0.0728`, `10`) a `140px-220px` architectural poster element rather than a small KPI badge (informs A, B, C).
   - *Reject:* Continuous kinetic loops that distract from reading or violate `prefers-reduced-motion`.

7. **Linear (`https://linear.app/`)**
   - *Design craft:* Keyboard-first responsiveness, crisp hairline rules on dark studio surfaces, and purposeful micro-feedback on focus and selection.
   - *Take:* Instant `0ms`-lag keyboard scrubber feedback on interactive sequences and engineered dark-mode surface hierarchy (informs A).
   - *Reject:* Purple/violet ambient glow gradients (`no-violet-pink-gradient` ban).

8. **Vitsoe / Dieter Rams Good Design Archive (`https://www.vitsoe.com/gb/about/good-design`)**
   - *Design craft:* Timeless typographic clarity, honest hierarchy, and structural alignment where every rule and label earns its pixel.
   - *Take:* Removing every decorative container around charts so axes, whiskers, and labels sit directly on the page grid (informs B and C).
   - *Reject:* Overly austere single-scale typography that feels flat.

9. **Kinfolk (`https://www.kinfolk.com/`)**
   - *Design craft:* Print-magazine pacing with clear chapter numbers, generous leading, and dramatic contrast between display titles and metadata captions.
   - *Take:* Numbered chapter headers and wide editorial margins on desktop (informs B).
   - *Reject:* Decorative drop caps that disrupt scannable numeric claims.

10. **Apple MacBook Pro Product Story (`https://www.apple.com/macbook-pro/`)**
    - *Design craft:* Scroll-linked reveal choreography where one focal visual transitions between states while callout numerals anchor the user's eye.
    - *Take:* Scroll-scrubbed state transitions that remain 100% legible at their resting state without JS (informs B).
    - *Reject:* Scroll-jacking that locks vertical wheel velocity.

---

## Part 3: Derived Design Rules and Direction Mapping

| Derived Rule | Rationale | Informs |
| --- | --- | --- |
| **1. Giant Hero Numerals (120px to 220px)** | Makes the statistical finding (`-0.0728`, `3,191`, `10`) the unmistakable visual anchor in a 1-second squint test. | A, B, C |
| **2. Solid Color-Blocked Stages, Zero Card Grids** | Replaces AI-looking rounded card grids with full-bleed tonal bands, asymmetric splits, and architectural planes. | A, B, C |
| **3. Owned Identity Without the Wordmark** | Each direction uses a distinct typographic voice, palette, and geometric/chart signature recognizable with the logo covered. | A, B, C |
| **4. Calibrated Easing & Reduced-Motion Parity** | Exponential/deceleration curves (`cubic-bezier(0.16, 1, 0.3, 1)`, `(0.22, 1, 0.36, 1)`) with `prefers-reduced-motion: reduce` static equivalence. | A, B, C |
| **5. Real-Data Generative & Vector Imagery** | Replaces stock/AI pictures with 3,191-match `<canvas>` fields (B), pitch/court SVG line-work (A), and double-T stepped monoliths (C). | A, B, C |
| **6. Visual-First Evidence + Table Disclosure** | Every metric, scoreboard, and sequence renders visually first; full HTML tables sit behind `"View as table"` controls. | A, B, C |
| **7. Strict Statistical & Accessibility Floor** | Interval-generated headlines via `verdict.js`, explicit sample disclosure on Streaks, WCAG 2.2 AA in both themes, `>= 12px` text, `>= 44px` targets. | A, B, C |
