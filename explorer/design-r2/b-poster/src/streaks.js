import { scaleLinear } from "d3-scale";
import { area as d3Area, line as d3Line, curveMonotoneX } from "d3-shape";
import streaksSample from "./data/streaks-sample.json";
import { formatBandHeadline } from "./lib/verdict.js";
import { initTheme } from "./lib/theme.js";

const SVG_NS = "http://www.w3.org/2000/svg";
let activeDatasetId = "nba";
let activeGameIdx = 0;

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function renderChapter1(ds) {
  document.getElementById("streaks-scope").textContent = `${ds.count} sample matches | mean p = ${(ds.meanProb * 100).toFixed(1)}%`;
  document.getElementById("streaks-hero-numeral").textContent = String(ds.longestHit.length);
  document.getElementById("streaks-verdict-headline").textContent = formatBandHeadline({
    observed: ds.longestHit.length,
    p05: ds.nullBand.hit.p05,
    p95: ds.nullBand.hit.p95,
    meanProb: ds.meanProb,
    modelLabel: ds.modelLabel,
  });

  const host = document.getElementById("envelope-plate");
  host.innerHTML = "";
  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 620;
  const height = 270;
  const padL = 36;
  const padR = 24;
  const padT = 36;
  const padB = 42;

  const maxK = Math.max(ds.nullBand.hit.p95 + 3, ds.longestHit.length + 3, 16);
  const x = scaleLinear().domain([1, maxK]).range([padL, width - padR]);
  const y = scaleLinear().domain([0, 1]).range([height - padB, padT + 24]);

  // Smooth density envelope centered at p50 spanning p05..p95
  const mean = ds.nullBand.hit.p50;
  const sigma = Math.max(1.4, (ds.nullBand.hit.p95 - ds.nullBand.hit.p05) / 3.29);
  const pts = [];
  for (let k = 1; k <= maxK; k += 0.4) {
    const z = (k - mean) / sigma;
    pts.push({ k, d: Math.exp(-0.5 * z * z) });
  }

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `Monte Carlo null band for ${ds.label}`,
  });

  const bandPts = pts.filter((p) => p.k >= ds.nullBand.hit.p05 && p.k <= ds.nullBand.hit.p95);
  const areaGen = d3Area().x((d) => x(d.k)).y0(y(0)).y1((d) => y(d.d)).curve(curveMonotoneX);
  const lineGen = d3Line().x((d) => x(d.k)).y((d) => y(d.d)).curve(curveMonotoneX);

  svg.appendChild(el("path", { d: areaGen(bandPts), fill: "var(--blue)", opacity: 0.22 }));
  svg.appendChild(el("path", { d: lineGen(pts), fill: "none", stroke: "var(--blue)", "stroke-width": 2.5 }));

  // p05 and p95 dashed limits
  for (const bound of [
    { val: ds.nullBand.hit.p05, label: `p05 (${ds.nullBand.hit.p05})` },
    { val: ds.nullBand.hit.p95, label: `p95 (${ds.nullBand.hit.p95})` },
  ]) {
    svg.appendChild(el("line", { x1: x(bound.val), y1: padT, x2: x(bound.val), y2: height - padB, stroke: "var(--muted)", "stroke-width": 1.5, "stroke-dasharray": "4 4" }));
    svg.appendChild(el("text", { x: x(bound.val), y: padT - 8, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, bound.label));
  }

  // Observed run marker
  const obsX = x(ds.longestHit.length);
  svg.appendChild(el("line", { x1: obsX, y1: padT + 14, x2: obsX, y2: height - padB, stroke: "var(--accent)", "stroke-width": 3 }));
  svg.appendChild(el("circle", { cx: obsX, cy: padT + 14, r: 6, fill: "var(--accent)" }));
  svg.appendChild(el("text", { x: obsX, y: padT + 4, "text-anchor": "middle", fill: "var(--accent)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "700" }, `Observed ${ds.longestHit.length}`));

  for (const tk of x.ticks(isMobile ? 5 : 7)) {
    svg.appendChild(el("text", { x: x(tk), y: height - 14, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" }, String(tk)));
  }

  host.appendChild(svg);
}

function positionTooltip(targetEl, g) {
  const tip = document.getElementById("atlas-tooltip");
  if (!tip || !targetEl) return;
  const r = targetEl.getBoundingClientRect();
  if (r.width === 0 && r.height === 0) return;
  tip.textContent = `#${g.index} (${g.date}) | ${g.home} vs ${g.away} | ${(g.predictedProb * 100).toFixed(0)}% | ${g.hit ? "Hit" : "Miss"}`;
  tip.removeAttribute("hidden");
  const tipRect = tip.getBoundingClientRect();
  const left = Math.max(8, Math.min(window.innerWidth - tipRect.width - 8, r.left + r.width / 2 - tipRect.width / 2));
  const top = Math.max(8, r.top - tipRect.height - 10);
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function hideTooltip() {
  const tip = document.getElementById("atlas-tooltip");
  if (tip) tip.setAttribute("hidden", "");
}

function updateInspector(ds, idx) {
  const g = ds.games[idx];
  if (!g) return;
  document.getElementById("game-inspector").innerHTML = `
    <span><strong>Game #${g.index} (${g.date}):</strong> ${g.home} vs ${g.away}</span>
    <span>Pick: <strong>${g.pick}</strong> at p = ${(g.predictedProb * 100).toFixed(0)}% | Outcome: <strong>${g.hit ? "Hit" : "Miss"}</strong></span>
  `;
}

function renderSequenceAtlas(ds, showTip = false) {
  const host = document.getElementById("sequence-atlas");
  host.innerHTML = "";
  const games = ds.games;
  if (activeGameIdx >= games.length) activeGameIdx = 0;

  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 940;
  const perRow = isMobile ? 30 : games.length;
  const rowCount = Math.ceil(games.length / perRow);
  const rowH = isMobile ? 132 : 240;
  const height = rowCount * rowH;
  const padL = isMobile ? 38 : 54;
  const padR = isMobile ? 10 : 20;
  const slotW = (width - padL - padR) / perRow;
  const runStart = ds.longestHit.startIndex;
  const runEnd = ds.longestHit.endIndex;

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${ds.label} 60-game sequence ribbon`,
  });

  let selectedNode = null;

  for (let r = 0; r < rowCount; r++) {
    const startIdx = r * perRow;
    const endIdx = Math.min(games.length - 1, startIdx + perRow - 1);
    const baseY = r * rowH + (isMobile ? 74 : 126);

    if (runStart <= endIdx && runEnd >= startIdx) {
      const localStart = Math.max(runStart, startIdx) - startIdx;
      const localEnd = Math.min(runEnd, endIdx) - startIdx;
      const rx = padL + localStart * slotW - 2;
      const rw = (localEnd - localStart + 1) * slotW + 2;
      svg.appendChild(el("rect", { x: rx, y: r * rowH + (isMobile ? 18 : 26), width: rw, height: isMobile ? 102 : 186, fill: "var(--bg-alt)", stroke: "var(--accent)", "stroke-width": 1.2, "stroke-dasharray": "4 3" }));
      if (r === Math.floor(runStart / perRow)) {
        svg.appendChild(el("text", { x: rx + rw / 2, y: r * rowH + (isMobile ? 13 : 18), "text-anchor": "middle", fill: "var(--accent)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "700" }, `LONGEST RUN (${ds.longestHit.length})`));
      }
    }

    svg.appendChild(el("line", { x1: padL, y1: baseY, x2: width - padR, y2: baseY, stroke: "var(--ink)", "stroke-width": 1.5 }));
    svg.appendChild(el("text", { x: 4, y: baseY - 24, fill: "var(--blue)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "600" }, "HIT"));
    svg.appendChild(el("text", { x: 4, y: baseY + 32, fill: "var(--ochre)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "600" }, "MISS"));

    for (let idx = startIdx; idx <= endIdx; idx++) {
      const g = games[idx];
      const cx = padL + (idx - startIdx) * slotW + slotW / 2;
      const mag = isMobile ? Math.round(16 + g.predictedProb * 32) : Math.round(28 + g.predictedProb * 64);
      const cy = g.hit ? baseY - mag : baseY + mag;
      const isSel = idx === activeGameIdx;

      const group = el("g", { style: "cursor: pointer;" });
      group.appendChild(el("line", { x1: cx, y1: baseY, x2: cx, y2: cy, stroke: g.hit ? "var(--blue)" : "var(--ochre)", "stroke-width": isSel ? 3 : 2 }));
      const dot = el("circle", {
        cx,
        cy,
        r: isSel ? 5.5 : 4,
        fill: g.hit ? "var(--blue)" : "var(--plate)",
        stroke: isSel ? "var(--accent)" : g.hit ? "none" : "var(--ochre)",
        "stroke-width": isSel ? 2.5 : 2,
      });
      group.appendChild(dot);

      if (isSel) selectedNode = dot;

      group.addEventListener("mouseenter", () => {
        activeGameIdx = idx;
        updateInspector(ds, idx);
        positionTooltip(dot, g);
      });
      group.addEventListener("mouseleave", hideTooltip);
      group.addEventListener("click", () => {
        activeGameIdx = idx;
        renderSequenceAtlas(ds, true);
      });
      svg.appendChild(group);
    }
  }

  host.appendChild(svg);
  updateInspector(ds, activeGameIdx);
  if (showTip && selectedNode) {
    positionTooltip(selectedNode, games[activeGameIdx]);
  }

  document.getElementById("seq-table-wrap").innerHTML = `
    <table>
      <thead>
        <tr><th class="num">#</th><th>Date</th><th>Matchup</th><th>Pick</th><th class="num">Prob</th><th>Outcome</th></tr>
      </thead>
      <tbody>
        ${games
          .map(
            (g) => `
          <tr>
            <td class="num">${g.index}</td><td>${g.date}</td><td>${g.home} vs ${g.away}</td><td>${g.pick}</td><td class="num">${(g.predictedProb * 100).toFixed(0)}%</td><td>${g.hit ? "Hit" : "Miss"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderTeamRuns(ds) {
  document.getElementById("team-runs-list").innerHTML = ds.teamRuns
    .map((t) => {
      const wins = Array.from({ length: t.win }, () => `<span class="po-dot-win" title="Win"></span>`).join("");
      const losses = Array.from({ length: t.losing }, () => `<span class="po-dot-loss" title="Loss"></span>`).join("");
      return `
        <div class="po-team-item">
          <div><strong>${t.team}</strong><div class="po-scope-note">Unbeaten ${t.unbeaten}</div></div>
          <div class="po-team-dots">${wins}${losses}</div>
          <div class="po-scope-note">Win ${t.win} | Unbeaten ${t.unbeaten} | Losing ${t.losing}</div>
        </div>
      `;
    })
    .join("");

  document.getElementById("team-table-wrap").innerHTML = `
    <table>
      <thead><tr><th>Team</th><th class="num">Win</th><th class="num">Unbeaten</th><th class="num">Losing</th></tr></thead>
      <tbody>
        ${ds.teamRuns.map((t) => `<tr><td>${t.team}</td><td class="num">${t.win}</td><td class="num">${t.unbeaten}</td><td class="num">${t.losing}</td></tr>`).join("")}
      </tbody>
    </table>
  `;
}

function renderActiveDataset() {
  const ds = streaksSample.datasets[activeDatasetId];
  if (!ds) return;
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-view-btn") === activeDatasetId));
  });
  renderChapter1(ds);
  renderSequenceAtlas(ds, false);
  renderTeamRuns(ds);
}

function setupControls() {
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeDatasetId = btn.getAttribute("data-view-btn");
      activeGameIdx = 0;
      hideTooltip();
      renderActiveDataset();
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

  const atlas = document.getElementById("sequence-atlas");
  atlas.addEventListener("keydown", (e) => {
    const ds = streaksSample.datasets[activeDatasetId];
    if (!ds) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      activeGameIdx = (activeGameIdx + 1) % ds.games.length;
      renderSequenceAtlas(ds, true);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      activeGameIdx = (activeGameIdx - 1 + ds.games.length) % ds.games.length;
      renderSequenceAtlas(ds, true);
    } else if (e.key === "Home") {
      e.preventDefault();
      activeGameIdx = 0;
      renderSequenceAtlas(ds, true);
    } else if (e.key === "End") {
      e.preventDefault();
      activeGameIdx = ds.games.length - 1;
      renderSequenceAtlas(ds, true);
    }
  });
  atlas.addEventListener("blur", hideTooltip);
}

initTheme("alttez-r2-b-theme");
setupControls();
renderActiveDataset();

let lastMobile = window.innerWidth <= 640;
window.addEventListener("resize", () => {
  const nowMobile = window.innerWidth <= 640;
  if (nowMobile !== lastMobile) {
    lastMobile = nowMobile;
    const ds = streaksSample.datasets[activeDatasetId];
    renderChapter1(ds);
    renderSequenceAtlas(ds, false);
  }
});
