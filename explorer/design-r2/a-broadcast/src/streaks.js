import { scaleLinear } from "d3-scale";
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

function renderHero(ds) {
  document.getElementById("streaks-scope-pill").textContent = `${ds.count} sample games | Mean p = ${(ds.meanProb * 100).toFixed(1)}%`;
  document.getElementById("streaks-hero-numeral").textContent = String(ds.longestHit.length);
  document.getElementById("streaks-hero-unit").textContent = `Longest hit run vs ${ds.nullBand.hit.p05}-to-${ds.nullBand.hit.p95} chance band (${ds.nullBand.trials.toLocaleString("en-US")} trials)`;
  document.getElementById("streaks-verdict-headline").textContent = formatBandHeadline({
    observed: ds.longestHit.length,
    p05: ds.nullBand.hit.p05,
    p95: ds.nullBand.hit.p95,
    meanProb: ds.meanProb,
    modelLabel: ds.modelLabel,
  });

  document.getElementById("streaks-hero-meta").innerHTML = `
    <div class="bc-stat-box">
      <div class="bc-stat-label">Hit Rate (Sample)</div>
      <div class="bc-stat-val">${ds.hitCount} / ${ds.count}</div>
    </div>
    <div class="bc-stat-box">
      <div class="bc-stat-label">Longest Miss Run</div>
      <div class="bc-stat-val">${ds.longestMiss.length} (band ${ds.nullBand.miss.p05}..${ds.nullBand.miss.p95})</div>
    </div>
    <div class="bc-stat-box">
      <div class="bc-stat-label">Null Band Median</div>
      <div class="bc-stat-val">${ds.nullBand.hit.p50} consecutive hits</div>
    </div>
  `;
}

function renderNullBand(ds) {
  const host = document.getElementById("null-band-chart");
  host.innerHTML = "";
  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 920;
  const height = isMobile ? 200 : 190;
  const padL = isMobile ? 16 : 170;
  const padR = isMobile ? 16 : 70;
  const maxVal = Math.max(ds.nullBand.hit.p95 + 3, ds.longestHit.length + 3, 16);

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `Chance null band for ${ds.label}`,
  });

  const defs = el("defs");
  const pattern = el("pattern", {
    id: "bc-hatch",
    width: 8,
    height: 8,
    patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(45)",
  });
  pattern.appendChild(el("line", { x1: 0, y1: 0, x2: 0, y2: 8, stroke: "var(--border-strong)", "stroke-width": 2 }));
  defs.appendChild(pattern);
  svg.appendChild(defs);

  const x = scaleLinear().domain([0, maxVal]).range([padL, width - padR]);
  for (const tick of x.ticks(isMobile ? 5 : 8)) {
    const tx = x(tick);
    svg.appendChild(el("line", { x1: tx, y1: 20, x2: tx, y2: 158, stroke: "var(--border)", "stroke-width": 1 }));
    svg.appendChild(
      el(
        "text",
        { x: tx, y: 182, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--font-mono)", "font-size": "12" },
        String(tick)
      )
    );
  }

  const rows = [
    { label: "Hit Run Band", p05: ds.nullBand.hit.p05, p50: ds.nullBand.hit.p50, p95: ds.nullBand.hit.p95, obs: ds.longestHit.length, color: "var(--signal-good)", y: isMobile ? 56 : 58 },
    { label: "Miss Run Band", p05: ds.nullBand.miss.p05, p50: ds.nullBand.miss.p50, p95: ds.nullBand.miss.p95, obs: ds.longestMiss.length, color: "var(--signal-warn)", y: isMobile ? 124 : 114 },
  ];

  for (const r of rows) {
    svg.appendChild(
      el("text", { x: isMobile ? 8 : 12, y: isMobile ? r.y - 24 : r.y + 5, fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "13", "font-weight": "600" }, r.label)
    );
    const x05 = x(r.p05);
    const x95 = x(r.p95);
    const x50 = x(r.p50);
    const xObs = x(r.obs);

    svg.appendChild(
      el("rect", {
        x: x05,
        y: r.y - 13,
        width: Math.max(4, x95 - x05),
        height: 26,
        fill: "url(#bc-hatch)",
        stroke: "var(--border-strong)",
        "stroke-width": 1.5,
      })
    );
    svg.appendChild(el("line", { x1: x50, y1: r.y - 15, x2: x50, y2: r.y + 15, stroke: "var(--muted)", "stroke-width": 2, "stroke-dasharray": "3 3" }));
    svg.appendChild(
      el("polygon", {
        points: `${xObs},${r.y - 10} ${xObs + 10},${r.y} ${xObs},${r.y + 10} ${xObs - 10},${r.y}`,
        fill: r.color,
        stroke: "var(--deck)",
        "stroke-width": 2,
      })
    );
    svg.appendChild(
      el("text", { x: xObs, y: r.y - 16, "text-anchor": "middle", fill: "var(--ink)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "700" }, `Obs ${r.obs}`)
    );
  }

  host.appendChild(svg);
}

function updateGameInspector(ds, idx) {
  const g = ds.games[idx];
  if (!g) return;
  const insp = document.getElementById("game-inspector");
  const outcome = g.hit ? "HIT" : "MISS";
  insp.innerHTML = `
    <span><strong>Game #${g.index} (${g.date}):</strong> ${g.home} vs ${g.away}</span>
    <span>Pick: <strong>${g.pick}</strong> at p = ${(g.predictedProb * 100).toFixed(0)}% | Outcome: <strong>${outcome}</strong></span>
  `;
}

function renderSequence(ds) {
  const host = document.getElementById("sequence-chart");
  host.innerHTML = "";
  const games = ds.games;
  if (activeGameIdx >= games.length) activeGameIdx = 0;

  const isMobile = window.innerWidth <= 640;
  const width = isMobile ? 340 : 960;
  const perRow = isMobile ? 30 : games.length;
  const rowCount = Math.ceil(games.length / perRow);
  const rowHeight = isMobile ? 132 : 250;
  const height = rowCount * rowHeight;
  const padL = isMobile ? 36 : 54;
  const padR = isMobile ? 10 : 24;
  const slotW = (width - padL - padR) / perRow;
  const barW = Math.max(isMobile ? 5 : 6, slotW - (isMobile ? 2 : 3));

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": `${ds.label} 60-game sequence`,
  });

  const runStart = ds.longestHit.startIndex;
  const runEnd = ds.longestHit.endIndex;

  for (let r = 0; r < rowCount; r++) {
    const startIdx = r * perRow;
    const endIdx = Math.min(games.length - 1, startIdx + perRow - 1);
    const baselineY = r * rowHeight + (isMobile ? 74 : 132);

    if (runStart <= endIdx && runEnd >= startIdx) {
      const localStart = Math.max(runStart, startIdx) - startIdx;
      const localEnd = Math.min(runEnd, endIdx) - startIdx;
      const rx = padL + localStart * slotW - 2;
      const rw = (localEnd - localStart + 1) * slotW + 2;
      svg.appendChild(
        el("rect", {
          x: rx,
          y: r * rowHeight + (isMobile ? 18 : 26),
          width: rw,
          height: isMobile ? 104 : 196,
          fill: "var(--deck-alt)",
          stroke: "var(--accent-text)",
          "stroke-width": 1.5,
          "stroke-dasharray": "4 3",
        })
      );
      if (r === Math.floor(runStart / perRow)) {
        svg.appendChild(
          el(
            "text",
            {
              x: rx + rw / 2,
              y: r * rowHeight + (isMobile ? 13 : 18),
              "text-anchor": "middle",
              fill: "var(--accent-text)",
              "font-family": "var(--font-mono)",
              "font-size": "12",
              "font-weight": "700",
            },
            isMobile ? `RUN (${ds.longestHit.length})` : `LONGEST HIT RUN (${ds.longestHit.length})`
          )
        );
      }
    }

    svg.appendChild(el("line", { x1: padL, y1: baselineY, x2: width - padR, y2: baselineY, stroke: "var(--ink)", "stroke-width": 1.5 }));
    svg.appendChild(el("text", { x: 4, y: baselineY - 26, fill: "var(--signal-good)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "700" }, "HIT"));
    svg.appendChild(el("text", { x: 4, y: baselineY + 34, fill: "var(--signal-warn)", "font-family": "var(--font-mono)", "font-size": "12", "font-weight": "700" }, "MISS"));

    for (let idx = startIdx; idx <= endIdx; idx++) {
      const g = games[idx];
      const bx = padL + (idx - startIdx) * slotW + 1;
      const mag = isMobile ? Math.round(16 + g.predictedProb * 32) : Math.round(28 + g.predictedProb * 68);
      const isSel = idx === activeGameIdx;
      const rect = el("rect", {
        x: bx,
        y: g.hit ? baselineY - mag : baselineY + 2,
        width: barW,
        height: mag,
        fill: g.hit ? "var(--signal-good)" : "var(--deck)",
        stroke: isSel ? "var(--accent-text)" : g.hit ? "none" : "var(--signal-warn)",
        "stroke-width": isSel ? 2.5 : g.hit ? 0 : 2,
        style: "cursor: pointer;",
      });
      rect.addEventListener("mouseenter", () => {
        activeGameIdx = idx;
        updateGameInspector(ds, idx);
      });
      rect.addEventListener("click", () => {
        activeGameIdx = idx;
        renderSequence(ds);
      });
      svg.appendChild(rect);
    }
  }

  host.appendChild(svg);
  updateGameInspector(ds, activeGameIdx);

  const seqTable = document.getElementById("sequence-table-wrap");
  seqTable.innerHTML = `
    <table>
      <thead>
        <tr>
          <th class="num">#</th>
          <th>Date</th>
          <th>Matchup</th>
          <th>Pick</th>
          <th class="num">Prob</th>
          <th>Outcome</th>
        </tr>
      </thead>
      <tbody>
        ${games
          .map(
            (g) => `
          <tr>
            <td class="num">${g.index}</td>
            <td>${g.date}</td>
            <td>${g.home} vs ${g.away}</td>
            <td>${g.pick}</td>
            <td class="num">${(g.predictedProb * 100).toFixed(0)}%</td>
            <td>${g.hit ? "Hit" : "Miss"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderTeamRuns(ds) {
  const track = document.getElementById("team-runs-track");
  track.innerHTML = ds.teamRuns
    .map((t) => {
      const winBlocks = Array.from({ length: t.win }, () => `<span class="bc-seg" title="Win streak"></span>`).join("");
      const lossBlocks = Array.from({ length: t.losing }, () => `<span class="bc-seg-loss" title="Losing streak"></span>`).join("");
      return `
        <div class="bc-team-row">
          <div>
            <strong>${t.team}</strong>
            <div class="bc-tower-family">Unbeaten ${t.unbeaten}</div>
          </div>
          <div class="bc-team-segments" aria-label="${t.team}: ${t.win} win run, ${t.losing} losing run">
            ${winBlocks}
            ${lossBlocks}
          </div>
          <div class="bc-tower-metrics">
            <span>Win <strong>${t.win}</strong></span>
            <span>Unbeaten <strong>${t.unbeaten}</strong></span>
            <span>Losing <strong>${t.losing}</strong></span>
          </div>
        </div>
      `;
    })
    .join("");

  document.getElementById("team-runs-table-wrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Team</th>
          <th class="num">Win run</th>
          <th class="num">Unbeaten run</th>
          <th class="num">Losing run</th>
        </tr>
      </thead>
      <tbody>
        ${ds.teamRuns
          .map(
            (t) => `
          <tr>
            <td>${t.team}</td>
            <td class="num">${t.win}</td>
            <td class="num">${t.unbeaten}</td>
            <td class="num">${t.losing}</td>
          </tr>`
          )
          .join("")}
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
  renderHero(ds);
  renderNullBand(ds);
  renderSequence(ds);
  renderTeamRuns(ds);
}

function setupControls() {
  document.querySelectorAll("[data-view-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeDatasetId = btn.getAttribute("data-view-btn");
      activeGameIdx = 0;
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

  const seqEl = document.getElementById("sequence-chart");
  seqEl.addEventListener("keydown", (e) => {
    const ds = streaksSample.datasets[activeDatasetId];
    if (!ds) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      activeGameIdx = (activeGameIdx + 1) % ds.games.length;
      renderSequence(ds);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      activeGameIdx = (activeGameIdx - 1 + ds.games.length) % ds.games.length;
      renderSequence(ds);
    } else if (e.key === "Home") {
      e.preventDefault();
      activeGameIdx = 0;
      renderSequence(ds);
    } else if (e.key === "End") {
      e.preventDefault();
      activeGameIdx = ds.games.length - 1;
      renderSequence(ds);
    }
  });
}

initTheme("alttez-r2-a-theme");
setupControls();
renderActiveDataset();
let lastMobile = window.innerWidth <= 640;
window.addEventListener("resize", () => {
  const nowMobile = window.innerWidth <= 640;
  if (nowMobile !== lastMobile) {
    lastMobile = nowMobile;
    const ds = streaksSample.datasets[activeDatasetId];
    renderNullBand(ds);
    renderSequence(ds);
  }
});
