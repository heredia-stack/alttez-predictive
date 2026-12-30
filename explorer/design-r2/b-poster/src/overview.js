import { scaleLinear } from "d3-scale";
import { line as d3Line, area as d3Area, curveMonotoneX } from "d3-shape";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import overviewData from "./data/overview-data.json";
import { formatDiffHeadline } from "./lib/verdict.js";
import { initTheme } from "./lib/theme.js";

gsap.registerPlugin(ScrollTrigger);

const SVG_NS = "http://www.w3.org/2000/svg";
let activeViewId = "soccer_heldout";
let selectedCompId = null;
let canvasProgress = { value: 0 };
let manualSorted = false;
let dotPool = [];
let scrollTriggerInstance = null;

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function fmtSigned(val) {
  const s = val.toFixed(4);
  return val > 0 ? `+${s}` : s;
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function buildDotPool(view) {
  const count = view.matchesScored;
  const shares = view.outcomeShares.observed;
  const cats =
    shares.draw !== undefined
      ? [
          { key: "home", label: "Home win", share: shares.home, colorVar: "--blue" },
          { key: "draw", label: "Draw", share: shares.draw, colorVar: "--ochre" },
          { key: "away", label: "Away win", share: shares.away, colorVar: "--accent" },
        ]
      : [
          { key: "home", label: "Home win", share: shares.home, colorVar: "--blue" },
          { key: "away", label: "Away win", share: shares.away, colorVar: "--accent" },
        ];

  const nHome = Math.round(count * cats[0].share);
  const nDraw = cats.length === 3 ? Math.round(count * cats[1].share) : 0;

  const pool = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    let catIdx = 0;
    if (cats.length === 3) {
      if (i >= nHome && i < nHome + nDraw) catIdx = 1;
      else if (i >= nHome + nDraw) catIdx = 2;
    } else {
      if (i >= nHome) catIdx = 1;
    }

    // Constellation polar coordinates (normalized 0..1)
    const r = Math.sqrt((i + 0.5) / count) * 0.43;
    const theta = i * goldenAngle;
    const sx = 0.5 + Math.cos(theta) * r;
    const sy = 0.5 + Math.sin(theta) * r * 0.88;

    // Target outcome column coordinates (normalized 0..1)
    const colCount = cats.length;
    const colCenter = (catIdx + 0.5) / colCount;
    const localIdx = catIdx === 0 ? i : catIdx === 1 ? i - nHome : i - nHome - nDraw;
    const colsInBand = Math.max(18, Math.round(Math.sqrt(count / colCount) * 0.9));
    const row = Math.floor(localIdx / colsInBand);
    const col = localIdx % colsInBand;
    const totalRows = Math.ceil((count * cats[catIdx].share) / colsInBand);
    const bandW = 0.24;
    const tx = colCenter - bandW / 2 + (col / Math.max(1, colsInBand - 1)) * bandW;
    const ty = 0.86 - (row / Math.max(1, totalRows)) * 0.68;

    pool.push({ sx, sy, tx, ty, colorVar: cats[catIdx].colorVar });
  }
  return { pool, cats };
}

function drawMatchCanvas(view, cats) {
  const canvas = document.getElementById("match-field-canvas");
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(280, Math.round(rect.width));
  const h = Math.max(240, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const colors = {
    "--blue": getCssVar("--blue"),
    "--ochre": getCssVar("--ochre"),
    "--accent": getCssVar("--accent"),
  };

  const t = canvasProgress.value;
  const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  const radius = view.matchesScored > 5000 ? 1.55 : 1.95;

  for (let i = 0; i < dotPool.length; i++) {
    const d = dotPool[i];
    const x = (d.sx + (d.tx - d.sx) * eased) * w;
    const y = (d.sy + (d.ty - d.sy) * eased) * h;
    ctx.fillStyle = colors[d.colorVar];
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  if (eased > 0.65) {
    ctx.globalAlpha = (eased - 0.65) / 0.35;
    ctx.fillStyle = getCssVar("--ink");
    ctx.font = `600 13px ${getCssVar("--font-mono")}`;
    ctx.textAlign = "center";
    cats.forEach((c, idx) => {
      const cx = ((idx + 0.5) / cats.length) * w;
      ctx.fillText(`${c.label}: ${(c.share * 100).toFixed(1)}%`, cx, h - 14);
    });
    ctx.globalAlpha = 1;
  }
}

function renderChapter1(view) {
  const primary = view.comparisons.find((c) => c.id === view.verdict.primaryComparisonId) || view.comparisons[0];
  document.getElementById("edition-scope").textContent = `${view.matchesScored.toLocaleString("en-US")} scored matches (${view.period})`;
  document.getElementById("poster-hero-numeral").textContent = fmtSigned(primary.mean);
  document.getElementById("verdict-headline").textContent = formatDiffHeadline({
    leadModel: view.verdict.leadModel,
    vsModel: view.verdict.vsModel,
    metricName: view.metricName,
    mean: primary.mean,
    low: primary.low,
    high: primary.high,
    scope: view.scope,
  });
  document.getElementById("canvas-title").textContent = `${view.matchesScored.toLocaleString("en-US")} Matches: Constellation to Outcome Share`;
  document.getElementById("footer-cmd").textContent = view.command;

  const built = buildDotPool(view);
  dotPool = built.pool;
  const legend = document.getElementById("canvas-legend");
  legend.innerHTML = built.cats
    .map(
      (c) => `<span><span class="po-swatch" style="background: var(${c.colorVar});"></span>${c.label}: ${(c.share * 100).toFixed(1)}%</span>`
    )
    .join("");

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (scrollTriggerInstance) {
    scrollTriggerInstance.kill();
    scrollTriggerInstance = null;
  }

  if (reduced) {
    canvasProgress.value = manualSorted ? 1 : 0.35;
    drawMatchCanvas(view, built.cats);
  } else {
    canvasProgress.value = manualSorted ? 1 : 0;
    drawMatchCanvas(view, built.cats);
    scrollTriggerInstance = ScrollTrigger.create({
      trigger: "#chapter-1",
      start: "top top",
      end: "bottom top",
      scrub: 0.4,
      onUpdate: (self) => {
        if (!manualSorted) {
          canvasProgress.value = Math.min(1, self.progress * 1.8);
          drawMatchCanvas(view, built.cats);
        }
      },
    });
  }
}

function renderChapter2(view) {
  const host = document.getElementById("calibration-plate");
  host.innerHTML = "";
  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 900;
  const height = isMobile ? 280 : 340;
  const padL = isMobile ? 48 : 74;
  const padR = isMobile ? 20 : 48;
  const padT = 32;
  const padB = 48;

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${view.label} calibration and draw-bias diagnostic`,
  });

  if (view.sport === "Soccer") {
    document.getElementById("cal-heading").textContent = "Draw Over-Prediction vs Observed Frequency";
    document.getElementById("cal-prose").textContent =
      "Legacy Poisson predicted draws 28.1% to 28.3% of the time against 23.3% observed. Matches given a 0.44 draw probability drew 29% of the time, and those given 0.53 drew 23%.";

    const x = scaleLinear().domain([0.15, 0.58]).range([padL, width - padR]);
    const y = scaleLinear().domain([0.15, 0.58]).range([height - padB, padT]);

    // Consistency band around 45-degree diagonal (+/- 0.020 Elo ordinal draw ECE)
    const diagPts = [
      { p: 0.16, lo: 0.14, hi: 0.18 },
      { p: 0.35, lo: 0.33, hi: 0.37 },
      { p: 0.56, lo: 0.54, hi: 0.58 },
    ];
    const bandPath = d3Area()
      .x((d) => x(d.p))
      .y0((d) => y(d.lo))
      .y1((d) => y(d.hi))
      .curve(curveMonotoneX)(diagPts);
    svg.appendChild(el("path", { d: bandPath, fill: "var(--border)", opacity: 0.5 }));
    svg.appendChild(
      el("line", {
        x1: x(0.16),
        y1: y(0.16),
        x2: x(0.56),
        y2: y(0.56),
        stroke: "var(--sage)",
        "stroke-width": 2,
        "stroke-dasharray": "6 4",
      })
    );

    // Exact published points from docs/validation_soccer.md (zero interpolated points)
    const isHeldout = view.id === "soccer_heldout";
    const poiPts = isHeldout
      ? [
          { p: 0.283, o: 0.233, lbl: "Mean (0.283, 0.233)" },
          { p: 0.44, o: 0.29, lbl: "(0.44, 0.29)" },
          { p: 0.53, o: 0.23, lbl: "(0.53, 0.23)" },
        ]
      : [
          { p: 0.281, o: 0.233, lbl: "Mean (0.281, 0.233)" },
          { p: 0.44, o: 0.29, lbl: "(0.44, 0.29)" },
          { p: 0.53, o: 0.23, lbl: "(0.53, 0.23)" },
        ];
    const eloPt = isHeldout
      ? { p: 0.224, o: 0.233, ece: 0.020, name: "Elo ordinal (0.224 vs 0.233 obs)" }
      : { p: 0.228, o: 0.233, ece: 0.014, name: "Elo only (0.228 vs 0.233 obs)" };

    const genLine = d3Line()
      .x((d) => x(d.p))
      .y((d) => y(d.o));

    svg.appendChild(el("path", { d: genLine(poiPts), fill: "none", stroke: "var(--accent)", "stroke-width": 3.5 }));

    for (const pt of poiPts) {
      svg.appendChild(el("circle", { cx: x(pt.p), cy: y(pt.o), r: 5.5, fill: "var(--accent)", stroke: "var(--plate)", "stroke-width": 2 }));
    }

    // Elo published draw mean + ECE tick
    svg.appendChild(el("line", { x1: x(eloPt.p), y1: y(eloPt.o - eloPt.ece), x2: x(eloPt.p), y2: y(eloPt.o + eloPt.ece), stroke: "var(--blue)", "stroke-width": 2.5 }));
    svg.appendChild(el("rect", { x: x(eloPt.p) - 5, y: y(eloPt.o) - 5, width: 10, height: 10, fill: "var(--blue)", stroke: "var(--plate)", "stroke-width": 2 }));

    // Direct labels placed clear of strokes
    svg.appendChild(el("text", { x: x(eloPt.p) - 10, y: y(eloPt.o) - 16, "text-anchor": isMobile ? "start" : "end", fill: "var(--blue)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "600" }, isMobile ? "Elo (0.224)" : eloPt.name));
    svg.appendChild(el("text", { x: x(0.53), y: y(0.23) + 22, "text-anchor": "end", fill: "var(--accent)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "600" }, "Poisson raw: 0.44->29%, 0.53->23%"));
    svg.appendChild(el("text", { x: x(0.56), y: y(0.56) - 8, "text-anchor": "end", fill: "var(--sage)", "font-family": "var(--font-mono)", "font-size": "12" }, "Perfect calibration"));

    for (const tk of [0.2, 0.3, 0.4, 0.5]) {
      svg.appendChild(el("text", { x: x(tk), y: height - 14, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, tk.toFixed(1)));
      svg.appendChild(el("text", { x: padL - 10, y: y(tk) + 4, "text-anchor": "end", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, tk.toFixed(1)));
    }
    svg.appendChild(el("text", { x: (padL + width - padR) / 2, y: height - 2, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, "Predicted draw probability"));
  } else {
    document.getElementById("cal-heading").textContent = "Elo vs Closing Line Accuracy & Brier";
    document.getElementById("cal-prose").textContent =
      "Across 7,764 lined NBA games, MOV Elo improves over vanilla Elo (log loss -0.0055), while the Elo + market blend reproduces the market closing line (Brier 0.2070 vs 0.2067).";

    const rows = view.scoreboard;
    const x = scaleLinear().domain([0.19, 0.255]).range([padL + 110, width - padR]);
    const yStep = (height - padT - padB) / rows.length;
    rows.forEach((r, i) => {
      const cy = padT + i * yStep + yStep / 2;
      const b = parseFloat(r.brier);
      svg.appendChild(el("line", { x1: padL + 110, y1: cy, x2: x(b), y2: cy, stroke: r.highlight ? "var(--accent)" : "var(--blue)", "stroke-width": 3 }));
      svg.appendChild(el("circle", { cx: x(b), cy, r: 6, fill: r.highlight ? "var(--accent)" : "var(--blue)" }));
      svg.appendChild(el("text", { x: 8, y: cy + 4, fill: "var(--ink)", "font-family": "var(--font-sans)", "font-size": "13", "font-weight": r.highlight ? "700" : "500" }, isMobile ? r.model.slice(0, 18) : r.model));
      svg.appendChild(el("text", { x: x(b) + 10, y: cy + 4, fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "12" }, r.brier));
    });
  }

  host.appendChild(svg);
}

function renderChapter3(view) {
  const host = document.getElementById("bootstrap-plate");
  host.innerHTML = "";
  const comps = view.comparisons;
  if (!selectedCompId || !comps.some((c) => c.id === selectedCompId)) {
    selectedCompId = view.verdict.primaryComparisonId || comps[0].id;
  }

  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 900;
  const rowH = isMobile ? 82 : 64;
  const padL = isMobile ? 16 : 240;
  const padR = isMobile ? 16 : 195;
  const padT = 32;
  const padB = 38;
  const height = padT + comps.length * rowH + padB;

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${view.label} paired bootstrap forest plot`,
  });

  const x = scaleLinear().domain(view.domain).range([padL, width - padR]);
  for (const t of x.ticks(isMobile ? 4 : 5)) {
    const tx = x(t);
    svg.appendChild(
      el("line", {
        x1: tx,
        y1: padT - 6,
        x2: tx,
        y2: height - padB,
        stroke: t === 0 ? "var(--ink)" : "var(--border)",
        "stroke-width": t === 0 ? 2 : 1,
        "stroke-dasharray": t === 0 ? "5 4" : null,
      })
    );
    svg.appendChild(
      el("text", { x: tx, y: height - 10, "text-anchor": "middle", fill: t === 0 ? "var(--ink)" : "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, t === 0 ? "0.000" : t.toFixed(2))
    );
  }

  comps.forEach((comp, idx) => {
    const rowTop = padT + idx * rowH;
    const cy = isMobile ? rowTop + 52 : rowTop + rowH / 2;
    const xLo = x(comp.low);
    const xHi = x(comp.high);
    const xMean = x(comp.mean);
    const isPrimary = comp.id === view.verdict.primaryComparisonId;
    const color = comp.crossesZero ? "var(--neutral)" : comp.mean < 0 ? "var(--blue)" : "var(--accent)";

    const g = el("g", { style: "cursor: pointer;" });
    g.appendChild(el("rect", { x: 0, y: rowTop + 4, width, height: rowH - 8, fill: comp.id === selectedCompId ? "var(--bg-alt)" : "transparent" }));

    if (isMobile) {
      g.appendChild(el("text", { x: 8, y: rowTop + 22, fill: "var(--ink)", "font-family": "var(--font-sans)", "font-size": "13", "font-weight": isPrimary ? "700" : "500" }, comp.label));
      g.appendChild(el("text", { x: width - 8, y: rowTop + 22, "text-anchor": "end", fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "12" }, fmtSigned(comp.mean)));
    } else {
      g.appendChild(el("text", { x: 12, y: cy + 5, fill: "var(--ink)", "font-family": "var(--font-sans)", "font-size": "15", "font-weight": isPrimary ? "700" : "500" }, comp.label));
      g.appendChild(el("text", { x: width - 10, y: cy + 5, "text-anchor": "end", fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "13" }, `${fmtSigned(comp.mean)} [${fmtSigned(comp.low)}, ${fmtSigned(comp.high)}]`));
    }

    g.appendChild(el("line", { x1: xLo, y1: cy, x2: xHi, y2: cy, stroke: color, "stroke-width": isPrimary ? 3.5 : 2.5 }));
    g.appendChild(el("line", { x1: xLo, y1: cy - 7, x2: xLo, y2: cy + 7, stroke: color, "stroke-width": 2 }));
    g.appendChild(el("line", { x1: xHi, y1: cy - 7, x2: xHi, y2: cy + 7, stroke: color, "stroke-width": 2 }));

    if (isPrimary) {
      g.appendChild(el("polygon", { points: `${xMean},${cy - 8} ${xMean + 8},${cy} ${xMean},${cy + 8} ${xMean - 8},${cy}`, fill: color, stroke: "var(--plate)", "stroke-width": 2 }));
    } else if (comp.crossesZero) {
      g.appendChild(el("circle", { cx: xMean, cy, r: 6.5, fill: "var(--plate)", stroke: color, "stroke-width": 2.5 }));
    } else {
      g.appendChild(el("circle", { cx: xMean, cy, r: 6.5, fill: color, stroke: "var(--plate)", "stroke-width": 2 }));
    }

    g.addEventListener("mouseenter", () => updateBootInspector(comp, view.metricName));
    g.addEventListener("click", () => {
      selectedCompId = comp.id;
      updateBootInspector(comp, view.metricName);
      renderChapter3(view);
    });
    svg.appendChild(g);
  });

  host.appendChild(svg);
  updateBootInspector(comps.find((c) => c.id === selectedCompId) || comps[0], view.metricName);

  document.getElementById("boot-table-wrap").innerHTML = `
    <table>
      <thead>
        <tr><th>Comparison</th><th class="num">${view.metricName} diff [95% CI]</th><th class="num">RPS diff</th><th class="num">Log loss diff</th></tr>
      </thead>
      <tbody>
        ${comps
          .map(
            (c) => `
          <tr class="${c.id === view.verdict.primaryComparisonId ? "is-highlight" : ""}">
            <td>${c.label}</td>
            <td class="num">${fmtSigned(c.mean)} [${fmtSigned(c.low)}, ${fmtSigned(c.high)}]</td>
            <td class="num">${c.rps}</td>
            <td class="num">${c.logLoss}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function updateBootInspector(comp, metricName) {
  document.getElementById("boot-inspector").innerHTML = `
    <span><strong>${comp.label}:</strong> ${metricName} ${fmtSigned(comp.mean)} [${fmtSigned(comp.low)}, ${fmtSigned(comp.high)}]</span>
    <span>Log loss: ${comp.logLoss}</span>
  `;
}

function renderChapter4(view) {
  const host = document.getElementById("dotstrip-plate");
  host.innerHTML = "";
  const rows = [...view.scoreboard].sort((a, b) => parseFloat(a.brier) - parseFloat(b.brier));
  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 900;
  const rowH = isMobile ? 64 : 48;
  const padL = isMobile ? 12 : 230;
  const padR = isMobile ? 64 : 90;
  const padT = 32;
  const height = padT + rows.length * rowH + 34;

  const minB = Math.min(...rows.map((r) => parseFloat(r.brier))) - 0.015;
  const maxB = Math.max(...rows.map((r) => parseFloat(r.brier))) + 0.015;
  const x = scaleLinear().domain([minB, maxB]).range([padL, width - padR]);

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${view.label} Brier score dot strip`,
  });

  svg.appendChild(el("text", { x: padL, y: 18, fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, "BRIER SCORE (LOWER IS BETTER)"));

  rows.forEach((r, idx) => {
    const top = padT + idx * rowH;
    const cy = isMobile ? top + 40 : top + rowH / 2;
    const bx = x(parseFloat(r.brier));
    const color = r.highlight ? "var(--accent)" : /Poisson raw/i.test(r.model) ? "var(--ochre)" : "var(--blue)";

    svg.appendChild(el("line", { x1: padL, y1: cy, x2: width - padR, y2: cy, stroke: "var(--border)", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: isMobile ? 8 : 10, y: isMobile ? top + 18 : cy + 4, fill: "var(--ink)", "font-family": "var(--font-sans)", "font-size": isMobile ? "13" : "14", "font-weight": r.highlight ? "700" : "500" }, r.model));
    svg.appendChild(el("circle", { cx: bx, cy, r: r.highlight ? 7.5 : 6, fill: color, stroke: "var(--plate)", "stroke-width": 2 }));
    svg.appendChild(el("text", { x: bx + 12, y: cy + 4, fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": r.highlight ? "700" : "500" }, r.brier));
  });

  host.appendChild(svg);

  const hasRps = rows.some((r) => r.rps !== "-");
  document.getElementById("score-table-wrap").innerHTML = `
    <table>
      <thead>
        <tr><th>Model</th><th>Family</th><th class="num">Brier</th><th class="num">${hasRps ? "RPS" : "ECE"}</th><th class="num">Log loss</th><th class="num">Accuracy</th></tr>
      </thead>
      <tbody>
        ${rows
          .map(
            (r) => `
          <tr class="${r.highlight ? "is-highlight" : ""}">
            <td>${r.model}</td><td>${r.family}</td><td class="num">${r.brier}</td><td class="num">${hasRps ? r.rps : r.ece}</td><td class="num">${r.logLoss}</td><td class="num">${r.accuracy}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderActiveView() {
  const view = overviewData.views[activeViewId];
  if (!view) return;
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-view-btn") === activeViewId));
  });
  renderChapter1(view);
  renderChapter2(view);
  renderChapter3(view);
  renderChapter4(view);
}

function setupControls() {
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeViewId = btn.getAttribute("data-view-btn");
      renderActiveView();
    });
  });

  const modeBtn = document.getElementById("canvas-mode-btn");
  modeBtn.addEventListener("click", () => {
    manualSorted = !manualSorted;
    modeBtn.setAttribute("aria-pressed", String(manualSorted));
    modeBtn.textContent = manualSorted ? "Reset constellation" : "Sort into outcomes";
    const view = overviewData.views[activeViewId];
    const { cats } = buildDotPool(view);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      canvasProgress.value = manualSorted ? 1 : 0;
      drawMatchCanvas(view, cats);
    } else {
      gsap.to(canvasProgress, {
        value: manualSorted ? 1 : 0,
        duration: 0.7,
        ease: "power3.out",
        onUpdate: () => drawMatchCanvas(view, cats),
      });
    }
  });

  document.querySelectorAll("[data-table-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.getAttribute("data-table-toggle"));
      if (!target) return;
      const isHidden = target.hasAttribute("hidden");
      if (isHidden) {
        target.removeAttribute("hidden");
        btn.setAttribute("aria-expanded", "true");
        btn.textContent = "Hide table";
      } else {
        target.setAttribute("hidden", "");
        btn.setAttribute("aria-expanded", "false");
        btn.textContent = "View as table";
      }
    });
  });
}

initTheme("alttez-r2-b-theme");
setupControls();
renderActiveView();

let lastMobile = window.innerWidth <= 640;
window.addEventListener("resize", () => {
  const view = overviewData.views[activeViewId];
  const { cats } = buildDotPool(view);
  drawMatchCanvas(view, cats);
  const nowMobile = window.innerWidth <= 640;
  if (nowMobile !== lastMobile) {
    lastMobile = nowMobile;
    renderChapter2(view);
    renderChapter3(view);
    renderChapter4(view);
  }
});
