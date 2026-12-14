import { scaleLinear } from "d3-scale";
import gsap from "gsap";
import overviewData from "./data/overview-data.json";
import { formatDiffHeadline } from "./lib/verdict.js";
import { initTheme } from "./lib/theme.js";

const SVG_NS = "http://www.w3.org/2000/svg";
let activeViewId = "soccer_heldout";
let selectedCompId = null;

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

function renderHero(view) {
  const primary = view.comparisons.find((c) => c.id === view.verdict.primaryComparisonId) || view.comparisons[0];
  document.getElementById("scope-pill").textContent = `${view.matchesScored.toLocaleString("en-US")} scored matches (${view.period})`;
  document.getElementById("hero-kicker").textContent = `${view.sport} Primary Paired Difference`;
  document.getElementById("hero-numeral").textContent = fmtSigned(primary.mean);
  document.getElementById("hero-unit").textContent = `${view.metricName} error delta (${primary.label})`;

  const headline = formatDiffHeadline({
    leadModel: view.verdict.leadModel,
    vsModel: view.verdict.vsModel,
    metricName: view.metricName,
    mean: primary.mean,
    low: primary.low,
    high: primary.high,
    scope: view.scope,
  });
  document.getElementById("verdict-headline").textContent = headline;

  const meta = document.getElementById("hero-meta");
  const abstained =
    view.matchesTotal && view.matchesTotal > view.matchesScored
      ? `${(view.matchesTotal - view.matchesScored).toLocaleString("en-US")} abstained`
      : "0 abstained";
  const servedRow = view.scoreboard.find((r) => r.highlight) || view.scoreboard[view.scoreboard.length - 1];

  meta.innerHTML = `
    <div class="bc-stat-box">
      <div class="bc-stat-label">95% Bootstrap CI</div>
      <div class="bc-stat-val">[${fmtSigned(primary.low)}, ${fmtSigned(primary.high)}]</div>
    </div>
    <div class="bc-stat-box">
      <div class="bc-stat-label">Sample Coverage</div>
      <div class="bc-stat-val">${view.matchesScored.toLocaleString("en-US")} (${abstained})</div>
    </div>
    <div class="bc-stat-box">
      <div class="bc-stat-label">Served Leader</div>
      <div class="bc-stat-val">${servedRow.model.replace(" (served)", "")}</div>
    </div>
  `;

  document.getElementById("footer-cmd").textContent = view.command;
}

function renderGauge(view) {
  const host = document.getElementById("gauge-chart");
  host.innerHTML = "";
  const comps = view.comparisons;
  if (!selectedCompId || !comps.some((c) => c.id === selectedCompId)) {
    selectedCompId = view.verdict.primaryComparisonId || comps[0].id;
  }

  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 920;
  const rowH = isMobile ? 84 : 66;
  const padL = isMobile ? 16 : 250;
  const padR = isMobile ? 16 : 195;
  const padT = isMobile ? 32 : 36;
  const padB = isMobile ? 36 : 42;
  const height = padT + comps.length * rowH + padB;

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${view.label} paired bootstrap comparisons`,
  });

  const x = scaleLinear().domain(view.domain).range([padL, width - padR]);
  const zeroX = x(0);

  // Subtle horizontal tracks & ticks
  const ticks = x.ticks(isMobile ? 4 : 5);
  for (const t of ticks) {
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
      el(
        "text",
        {
          x: tx,
          y: height - 10,
          "text-anchor": "middle",
          fill: t === 0 ? "var(--ink)" : "var(--muted)",
          "font-family": "var(--font-mono)",
          "font-size": "12",
          "font-weight": t === 0 ? "700" : "500",
        },
        t === 0 ? "0.000" : t.toFixed(2)
      )
    );
  }

  // Better / Worse direction cues
  svg.appendChild(
    el(
      "text",
      {
        x: padL,
        y: 18,
        fill: "var(--signal-good)",
        "font-family": "var(--font-mono)",
        "font-size": "12",
        "font-weight": "600",
      },
      isMobile ? "BETTER (<0)" : "LOWER ERROR (BETTER)"
    )
  );
  svg.appendChild(
    el(
      "text",
      {
        x: width - padR,
        y: 18,
        "text-anchor": "end",
        fill: "var(--signal-warn)",
        "font-family": "var(--font-mono)",
        "font-size": "12",
        "font-weight": "600",
      },
      isMobile ? "WORSE (>0)" : "HIGHER ERROR (WORSE)"
    )
  );

  comps.forEach((comp, idx) => {
    const rowTop = padT + idx * rowH;
    const cy = isMobile ? rowTop + 52 : rowTop + rowH / 2;
    const xLo = x(comp.low);
    const xHi = x(comp.high);
    const xMean = x(comp.mean);
    const isPrimary = comp.id === view.verdict.primaryComparisonId;
    const color = comp.crossesZero
      ? "var(--signal-neutral)"
      : comp.mean < 0
        ? "var(--signal-good)"
        : "var(--signal-warn)";

    const g = el("g", {
      class: "bc-gauge-row",
      style: "cursor: pointer;",
    });

    g.appendChild(
      el("rect", {
        x: 0,
        y: rowTop + 4,
        width,
        height: rowH - 8,
        fill: comp.id === selectedCompId ? "var(--deck-alt)" : "transparent",
        stroke: comp.id === selectedCompId ? "var(--border-strong)" : "none",
      })
    );

    if (isMobile) {
      g.appendChild(
        el(
          "text",
          {
            x: 8,
            y: rowTop + 22,
            fill: "var(--ink)",
            "font-family": "var(--font-sans)",
            "font-size": "13",
            "font-weight": isPrimary ? "700" : "500",
          },
          comp.label
        )
      );
      g.appendChild(
        el(
          "text",
          {
            x: width - 8,
            y: rowTop + 22,
            "text-anchor": "end",
            fill: "var(--ink)",
            "font-family": "var(--font-mono)",
            "font-size": "12",
            "font-weight": isPrimary ? "700" : "500",
          },
          fmtSigned(comp.mean)
        )
      );
    } else {
      g.appendChild(
        el(
          "text",
          {
            x: 14,
            y: cy + 5,
            fill: "var(--ink)",
            "font-family": "var(--font-sans)",
            "font-size": "15",
            "font-weight": isPrimary ? "700" : "500",
          },
          comp.label
        )
      );
    }

    // Capped 95% CI whisker
    g.appendChild(
      el("line", {
        x1: xLo,
        y1: cy,
        x2: xHi,
        y2: cy,
        stroke: color,
        "stroke-width": isPrimary ? 4 : 3,
      })
    );
    g.appendChild(el("line", { x1: xLo, y1: cy - 7, x2: xLo, y2: cy + 7, stroke: color, "stroke-width": 2.5 }));
    g.appendChild(el("line", { x1: xHi, y1: cy - 7, x2: xHi, y2: cy + 7, stroke: color, "stroke-width": 2.5 }));

    // Non-color redundant mark shape
    if (isPrimary) {
      g.appendChild(
        el("polygon", {
          points: `${xMean},${cy - 8} ${xMean + 8},${cy} ${xMean},${cy + 8} ${xMean - 8},${cy}`,
          fill: color,
          stroke: "var(--deck)",
          "stroke-width": 2,
        })
      );
    } else if (comp.crossesZero) {
      g.appendChild(
        el("circle", {
          cx: xMean,
          cy,
          r: 6.5,
          fill: "var(--deck)",
          stroke: color,
          "stroke-width": 3,
        })
      );
    } else {
      g.appendChild(
        el("circle", {
          cx: xMean,
          cy,
          r: 6.5,
          fill: color,
          stroke: "var(--deck)",
          "stroke-width": 2,
        })
      );
    }

    if (!isMobile) {
      g.appendChild(
        el(
          "text",
          {
            x: width - 12,
            y: cy + 5,
            "text-anchor": "end",
            fill: "var(--ink)",
            "font-family": "var(--font-mono)",
            "font-size": "13",
            "font-weight": isPrimary ? "700" : "500",
          },
          `${fmtSigned(comp.mean)} [${fmtSigned(comp.low)}, ${fmtSigned(comp.high)}]`
        )
      );
    }

    if (comp.annotation && !isMobile) {
      const anchorX = Math.max(padL + 10, Math.min(width - padR - 10, xMean));
      const alignRight = Math.abs(anchorX - zeroX) < 50 && anchorX < zeroX;
      g.appendChild(
        el(
          "text",
          {
            x: anchorX,
            y: cy - 14,
            "text-anchor": alignRight ? "end" : "middle",
            fill: "var(--accent-text)",
            "font-family": "var(--font-mono)",
            "font-size": "12",
            "font-weight": "700",
          },
          comp.annotation
        )
      );
    }

    g.addEventListener("click", () => {
      selectedCompId = comp.id;
      updateInspector(comp, view.metricName);
      renderGauge(view);
    });
    g.addEventListener("mouseenter", () => updateInspector(comp, view.metricName));

    svg.appendChild(g);
  });

  host.appendChild(svg);
  const current = comps.find((c) => c.id === selectedCompId) || comps[0];
  updateInspector(current, view.metricName);

  // Table fallback
  const tableWrap = document.getElementById("gauge-table-wrap");
  tableWrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Comparison</th>
          <th class="num">${view.metricName} diff [95% CI]</th>
          <th class="num">RPS diff [95% CI]</th>
          <th class="num">Log loss diff [95% CI]</th>
          <th>Verdict</th>
        </tr>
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
            <td>${c.crossesZero ? "Inconclusive (crosses 0)" : c.mean < 0 ? "Lower error" : "Higher error"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function updateInspector(comp, metricName) {
  const insp = document.getElementById("gauge-inspector");
  const status = comp.crossesZero
    ? "Interval crosses 0.000 (no measurable difference)"
    : comp.mean < 0
      ? "Interval below 0.000 (lower error than baseline)"
      : "Interval above 0.000 (higher error than baseline)";
  insp.innerHTML = `
    <span><strong>${comp.label}:</strong> ${metricName} ${fmtSigned(comp.mean)} [${fmtSigned(comp.low)}, ${fmtSigned(comp.high)}]</span>
    <span>Log loss: ${comp.logLoss} | ${status}</span>
  `;
}

function renderTimingTower(view) {
  const tower = document.getElementById("timing-tower");
  const rows = [...view.scoreboard].sort((a, b) => parseFloat(a.brier) - parseFloat(b.brier));
  const maxBrier = Math.max(...rows.map((r) => parseFloat(r.brier)));

  tower.innerHTML = rows
    .map((r) => {
      const brierVal = parseFloat(r.brier);
      const pct = Math.round((brierVal / maxBrier) * 100);
      const isLegacy = /Poisson raw/i.test(r.model);
      const cls = r.highlight ? "bc-tower-row is-served" : isLegacy ? "bc-tower-row is-legacy" : "bc-tower-row";
      const extraMetric = r.rps !== "-" ? `RPS ${r.rps}` : `ECE ${r.ece}`;
      return `
        <div class="${cls}">
          <div>
            <div class="bc-tower-model">${r.model}</div>
            <div class="bc-tower-family">${r.family}</div>
          </div>
          <div class="bc-tower-bar-track" aria-hidden="true">
            <div class="bc-tower-bar-fill" style="width: ${pct}%"></div>
          </div>
          <div class="bc-tower-metrics">
            <span>Brier <strong>${r.brier}</strong></span>
            <span>LogLoss <strong>${r.logLoss}</strong></span>
            <span>Acc <strong>${r.accuracy}</strong></span>
            <span>${extraMetric}</span>
          </div>
        </div>
      `;
    })
    .join("");

  const tableWrap = document.getElementById("scoreboard-table-wrap");
  const hasRps = rows.some((r) => r.rps !== "-");
  tableWrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Family</th>
          <th class="num">Brier</th>
          <th class="num">${hasRps ? "RPS" : "ECE"}</th>
          <th class="num">Log loss</th>
          <th class="num">Accuracy</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            (r) => `
          <tr class="${r.highlight ? "is-highlight" : ""}">
            <td>${r.model}</td>
            <td>${r.family}</td>
            <td class="num">${r.brier}</td>
            <td class="num">${hasRps ? r.rps : r.ece}</td>
            <td class="num">${r.logLoss}</td>
            <td class="num">${r.accuracy}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderSplitAndDiagnostic(view) {
  const yearlyList = document.getElementById("yearly-list");
  const yearlySub = document.getElementById("yearly-sub");

  if (view.yearly && view.yearly.length > 0) {
    yearlySub.textContent = "Per-year paired Brier difference (Elo ordinal minus Poisson raw).";
    yearlyList.innerHTML = view.yearly
      .map(
        (y) => `
        <div class="bc-year-item">
          <span class="bc-year-tag">${y.year}</span>
          <span>n = ${y.n.toLocaleString("en-US")} matches</span>
          <span><strong>${y.diff}</strong></span>
        </div>`
      )
      .join("");
  } else {
    yearlySub.textContent = "Pooled multi-season verification (2020-21 to 2025-26 / 2018 to 2025).";
    yearlyList.innerHTML = `
      <div class="state-box">
        No per-year held-out split table for this view; all ${view.matchesScored.toLocaleString("en-US")} fixtures are scored in the pooled comparison above.
      </div>
    `;
  }

  const diagBody = document.getElementById("diagnostic-body");
  if (view.id === "soccer_heldout") {
    diagBody.innerHTML = `
      <div class="bc-year-list">
        <div class="bc-year-item"><span class="bc-year-tag">OBS</span><span>Observed Home / Draw / Away</span><span><strong>0.467 / 0.233 / 0.300</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">ELO</span><span>Elo ordinal (served)</span><span><strong>0.476 / 0.224 / 0.300</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">POI</span><span>Poisson raw (legacy draw inflation)</span><span><strong>0.451 / 0.283 / 0.266</strong></span></div>
      </div>
    `;
  } else if (view.id === "soccer_diagnosis") {
    diagBody.innerHTML = `
      <div class="bc-year-list">
        <div class="bc-year-item"><span class="bc-year-tag">OBS</span><span>Observed Home / Draw / Away</span><span><strong>0.475 / 0.233 / 0.292</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">ELO</span><span>Elo only (baseline)</span><span><strong>0.485 / 0.228 / 0.287</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">POI</span><span>Poisson raw (flat draw curve)</span><span><strong>0.452 / 0.281 / 0.267</strong></span></div>
      </div>
    `;
  } else {
    diagBody.innerHTML = `
      <div class="bc-year-list">
        <div class="bc-year-item"><span class="bc-year-tag">MKT</span><span>Market closing line</span><span><strong>Brier 0.2067 | Log loss 0.5995</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">BLD</span><span>Elo + market blend (served)</span><span><strong>Brier 0.2070 | Log loss 0.6004</strong></span></div>
        <div class="bc-year-item"><span class="bc-year-tag">ELO</span><span>MOV Elo + Platt (unlined fallback)</span><span><strong>Brier 0.2173 | Log loss 0.6238</strong></span></div>
      </div>
    `;
  }
}

function animateEntrance() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  gsap.from(".bc-tower-row", {
    opacity: 0,
    y: 12,
    duration: 0.32,
    stagger: 0.035,
    ease: "power3.out",
    clearProps: "transform,opacity",
  });
}

function renderActiveView() {
  const view = overviewData.views[activeViewId];
  if (!view) return;
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-view-btn") === activeViewId));
  });
  renderHero(view);
  renderGauge(view);
  renderTimingTower(view);
  renderSplitAndDiagnostic(view);
  animateEntrance();
}

function setupControls() {
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeViewId = btn.getAttribute("data-view-btn");
      renderActiveView();
    });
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

initTheme("alttez-r2-a-theme");
setupControls();
renderActiveView();
let lastMobile = window.innerWidth <= 640;
window.addEventListener("resize", () => {
  const nowMobile = window.innerWidth <= 640;
  if (nowMobile !== lastMobile) {
    lastMobile = nowMobile;
    renderGauge(overviewData.views[activeViewId]);
  }
});
