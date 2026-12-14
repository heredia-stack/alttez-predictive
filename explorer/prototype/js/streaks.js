import { renderStreakStrip, renderNullBandChart } from "./charts.js";

const state = {
  payload: null,
  sportId: "nba",
  activeIndex: 0,
  showStripTable: false,
  showNullTable: false,
  barEls: [],
};

const els = {
  verdict: document.getElementById("streaks-verdict"),
  lead: document.getElementById("streaks-lead"),
  banner: document.getElementById("sample-banner"),
  sportBtns: Array.from(document.querySelectorAll("[data-sport-id]")),
  toggleStripBtn: document.getElementById("toggle-strip-view"),
  stripChartWrap: document.getElementById("strip-chart-wrap"),
  stripTableWrap: document.getElementById("strip-table-wrap"),
  stripTableBody: document.getElementById("strip-table-body"),
  gameInspector: document.getElementById("game-inspector"),
  toggleNullBtn: document.getElementById("toggle-null-view"),
  nullChartWrap: document.getElementById("null-chart-wrap"),
  nullTableWrap: document.getElementById("null-table-wrap"),
  nullTableBody: document.getElementById("null-table-body"),
  teamRunsBody: document.getElementById("team-runs-body"),
  tooltip: document.getElementById("chart-tooltip"),
};

function currentDataset() {
  return state.payload.datasets[state.sportId];
}

function buildHeadline(ds) {
  const lh = ds.longestHit;
  const band = ds.nullBand.hit;
  const status = lh.insideNullBand ? "sits inside" : "falls outside";
  const pct = Math.round(ds.meanProb * 100);
  return `A ${lh.length}-game hit run ${status} the ${band.p05}-to-${band.p95} chance band for a ${pct}% ${ds.modelLabel} sample`;
}

function updateInspector(ds, idx, evt, moveFocus) {
  state.activeIndex = idx;
  const g = ds.games[idx];
  const pct = Math.round(g.predictedProb * 100);
  const verdict = g.hit ? "Hit" : "Miss";
  els.gameInspector.textContent = `Game ${g.index} (${g.date}): ${g.home} vs ${g.away} | Pick: ${g.pick} | Predicted: ${g.predictedProb.toFixed(2)} (${pct} of 100) | Result: ${verdict}`;

  if (evt && evt.type === "mouseenter" && evt.clientX && evt.clientY) {
    els.tooltip.innerHTML = "";
    const title = document.createElement("strong");
    title.textContent = `Game ${g.index} (${g.date})`;
    const l1 = document.createElement("div");
    l1.textContent = `${g.home} vs ${g.away}`;
    const l2 = document.createElement("div");
    l2.textContent = `Predicted: ${pct}% (${pct} of 100) | ${verdict}`;
    els.tooltip.append(title, l1, l2);
    els.tooltip.hidden = false;
    const x = Math.min(window.innerWidth - 332, evt.clientX + 12);
    const y = Math.max(12, evt.clientY - 56);
    els.tooltip.style.left = `${x}px`;
    els.tooltip.style.top = `${y}px`;
  }

  if (moveFocus) {
    state.barEls = renderStreakStrip(els.stripChartWrap, ds, state.activeIndex, (nextIdx, nextEvt, mf) =>
      updateInspector(ds, nextIdx, nextEvt, mf)
    );
    if (state.barEls[idx]) state.barEls[idx].focus();
  }
}

function render() {
  const ds = currentDataset();

  els.verdict.textContent = buildHeadline(ds);
  els.lead.textContent = `${ds.hitCount} hits in ${ds.count} consecutive sample games (mean confidence ${ds.meanProb.toFixed(3)}). Longest miss run is ${ds.longestMiss.length} against a ${ds.nullBand.miss.p05}-to-${ds.nullBand.miss.p95} null band.`;
  els.banner.textContent = `${state.payload.note} Generated deterministically by ${state.payload.generator} (seed ${state.payload.seed}).`;

  els.sportBtns.forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.dataset.sportId === state.sportId));
  });

  // Strip chart vs table
  els.toggleStripBtn.textContent = state.showStripTable ? "View as chart" : "View as table";
  els.toggleStripBtn.setAttribute("aria-expanded", String(state.showStripTable));
  els.stripChartWrap.hidden = state.showStripTable;
  els.stripTableWrap.hidden = !state.showStripTable;

  if (!state.showStripTable) {
    state.barEls = renderStreakStrip(els.stripChartWrap, ds, state.activeIndex, (idx, evt, moveFocus) =>
      updateInspector(ds, idx, evt, moveFocus)
    );
  }
  updateInspector(ds, state.activeIndex, null, false);

  els.stripTableBody.innerHTML = "";
  ds.games.forEach((g) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="num">${g.index}</td>
      <td>${g.date}</td>
      <td>${g.home} vs ${g.away}</td>
      <td class="num">${g.predictedProb.toFixed(2)}</td>
      <td>${g.hit ? "Hit" : "Miss"}</td>
    `;
    els.stripTableBody.appendChild(tr);
  });

  // Null band chart vs table
  els.toggleNullBtn.textContent = state.showNullTable ? "View as chart" : "View as table";
  els.toggleNullBtn.setAttribute("aria-expanded", String(state.showNullTable));
  els.nullChartWrap.hidden = state.showNullTable;
  els.nullTableWrap.hidden = !state.showNullTable;

  if (!state.showNullTable) {
    renderNullBandChart(els.nullChartWrap, ds);
  }

  els.nullTableBody.innerHTML = `
    <tr>
      <td>Longest hit streak</td>
      <td class="num">${ds.longestHit.length}</td>
      <td class="num">${ds.nullBand.hit.p05}</td>
      <td class="num">${ds.nullBand.hit.p50}</td>
      <td class="num">${ds.nullBand.hit.p95}</td>
      <td>${ds.longestHit.insideNullBand ? "Inside 5th to 95th pct" : "Outside null band"}</td>
    </tr>
    <tr>
      <td>Longest miss streak</td>
      <td class="num">${ds.longestMiss.length}</td>
      <td class="num">${ds.nullBand.miss.p05}</td>
      <td class="num">${ds.nullBand.miss.p50}</td>
      <td class="num">${ds.nullBand.miss.p95}</td>
      <td>${ds.longestMiss.insideNullBand ? "Inside 5th to 95th pct" : "Outside null band"}</td>
    </tr>
  `;

  // Team runs
  els.teamRunsBody.innerHTML = "";
  ds.teamRuns.forEach((t) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${t.team}</td>
      <td class="num">${t.win}</td>
      <td class="num">${t.unbeaten}</td>
      <td class="num">${t.losing}</td>
    `;
    els.teamRunsBody.appendChild(tr);
  });
}

async function init() {
  const resp = await fetch("./data/streaks-sample.json");
  state.payload = await resp.json();

  els.sportBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sportId = btn.dataset.sportId;
      state.activeIndex = 0;
      render();
    });
  });

  els.toggleStripBtn.addEventListener("click", () => {
    state.showStripTable = !state.showStripTable;
    render();
  });

  els.toggleNullBtn.addEventListener("click", () => {
    state.showNullTable = !state.showNullTable;
    render();
  });

  els.stripChartWrap.addEventListener("mouseleave", () => {
    els.tooltip.hidden = true;
  });

  const ro = new ResizeObserver(() => {
    if (!state.payload) return;
    const ds = currentDataset();
    if (!state.showStripTable) {
      state.barEls = renderStreakStrip(els.stripChartWrap, ds, state.activeIndex, (idx, evt, mf) =>
        updateInspector(ds, idx, evt, mf)
      );
    }
    if (!state.showNullTable) {
      renderNullBandChart(els.nullChartWrap, ds);
    }
  });
  ro.observe(els.stripChartWrap);

  render();
}

init();
