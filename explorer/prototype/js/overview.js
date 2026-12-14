import { renderDotIntervalChart } from "./charts.js";
import { formatDiffHeadline } from "./verdict.js";

const state = {
  data: null,
  viewId: "soccer_heldout",
  modelFilter: "all",
  showDiffTable: false,
};

const els = {
  verdict: document.getElementById("overview-verdict"),
  lead: document.getElementById("overview-lead"),
  sportBtns: Array.from(document.querySelectorAll("[data-view-id]")),
  modelSelect: document.getElementById("model-filter"),
  toggleDiffBtn: document.getElementById("toggle-diff-view"),
  diffChartWrap: document.getElementById("diff-chart-wrap"),
  diffTableWrap: document.getElementById("diff-table-wrap"),
  diffTableBody: document.getElementById("diff-table-body"),
  diffMetricHeader: document.getElementById("diff-metric-header"),
  diffSubtitle: document.getElementById("diff-subtitle"),
  diffInspector: document.getElementById("diff-inspector"),
  tooltip: document.getElementById("chart-tooltip"),
  scoreboardTitle: document.getElementById("scoreboard-title"),
  scoreboardBody: document.getElementById("scoreboard-body"),
  scoreboardSource: document.getElementById("scoreboard-source"),
  yearlySection: document.getElementById("yearly-section"),
  yearlyBody: document.getElementById("yearly-body"),
};

function fmtSigned(v) {
  return (v > 0 ? "+" : "") + v.toFixed(4);
}

function showTooltip(row, evt) {
  const ci = `${fmtSigned(row.mean)} [${fmtSigned(row.low)}, ${fmtSigned(row.high)}]`;
  const note = row.crossesZero ? "Interval crosses zero (no measurable difference)." : "95% interval excludes zero.";
  els.diffInspector.textContent = `${row.label}: ${ci}. ${note}`;

  if (evt && evt.clientX && evt.clientY) {
    els.tooltip.innerHTML = "";
    const strong = document.createElement("strong");
    strong.textContent = row.label;
    const line1 = document.createElement("div");
    line1.textContent = `${state.data.views[state.viewId].metricName} diff: ${ci}`;
    const line2 = document.createElement("div");
    line2.textContent = note;
    els.tooltip.append(strong, line1, line2);
    els.tooltip.hidden = false;
    const x = Math.min(window.innerWidth - 332, evt.clientX + 12);
    const y = Math.max(12, evt.clientY - 48);
    els.tooltip.style.left = `${x}px`;
    els.tooltip.style.top = `${y}px`;
  }
}

function hideTooltip() {
  els.tooltip.hidden = true;
}

function getFilteredView() {
  const view = state.data.views[state.viewId];
  if (state.modelFilter === "all") return view;
  const comparisons = view.comparisons.filter((c) => c.model === state.modelFilter);
  const scoreboard = view.scoreboard.filter(
    (s) => s.family === state.modelFilter || s.family === "Baseline" || s.family === "Market"
  );
  return { ...view, comparisons, scoreboard };
}

function populateModelFilter(view) {
  const families = Array.from(new Set(view.comparisons.map((c) => c.model)));
  const prev = state.modelFilter;
  els.modelSelect.innerHTML = "";

  const allOpt = document.createElement("option");
  allOpt.value = "all";
  allOpt.textContent = "All models";
  els.modelSelect.appendChild(allOpt);

  families.forEach((f) => {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    els.modelSelect.appendChild(opt);
  });

  state.modelFilter = families.includes(prev) ? prev : "all";
  els.modelSelect.value = state.modelFilter;
}

function buildHeadline(view) {
  const v = view.verdict;
  const primary = view.comparisons.find((c) => c.id === v.primaryComparisonId) || view.comparisons[0];
  return formatDiffHeadline({
    leadModel: v.leadModel,
    vsModel: v.vsModel,
    metricName: view.metricName,
    mean: primary.mean,
    low: primary.low,
    high: primary.high,
    scope: view.scope,
  });
}

function buildLead(view) {
  const v = view.verdict;
  if (v.secondaryComparisonId) {
    const primary = view.comparisons.find((c) => c.id === v.primaryComparisonId);
    const secondary = view.comparisons.find((c) => c.id === v.secondaryComparisonId);
    if (primary && secondary && primary.mean !== 0) {
      const pct = Math.round((Math.abs(secondary.mean) / Math.abs(primary.mean)) * 100);
      return `${v.leadModel}'s edge over plain Elo is ${fmtSigned(secondary.mean)} ${view.metricName} [${fmtSigned(secondary.low)}, ${fmtSigned(secondary.high)}], about ${pct}% of the gap to ${v.vsModel}.`;
    }
  }
  return v.note;
}

function render() {
  const rawView = state.data.views[state.viewId];
  const view = getFilteredView();

  els.verdict.textContent = buildHeadline(rawView);
  els.lead.textContent = buildLead(rawView);

  els.sportBtns.forEach((btn) => {
    const active = btn.dataset.viewId === state.viewId;
    btn.setAttribute("aria-pressed", String(active));
  });

  els.diffSubtitle.textContent = `Model minus baseline (${rawView.metricName}, 95% date-block bootstrap CI). Negative values mean the first model is better; hollow marks cross zero.`;
  els.diffMetricHeader.textContent = `${rawView.metricName} diff (95% CI)`;

  // Chart vs Table toggle
  els.toggleDiffBtn.textContent = state.showDiffTable ? "View as chart" : "View as table";
  els.toggleDiffBtn.setAttribute("aria-expanded", String(state.showDiffTable));
  els.diffChartWrap.hidden = state.showDiffTable;
  els.diffTableWrap.hidden = !state.showDiffTable;

  if (!state.showDiffTable) {
    renderDotIntervalChart(els.diffChartWrap, view, showTooltip);
  }

  // Diff table equivalent
  els.diffTableBody.innerHTML = "";
  view.comparisons.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.role === "accent") tr.className = "is-accent";
    const ci = `${fmtSigned(row.mean)} [${fmtSigned(row.low)}, ${fmtSigned(row.high)}]`;
    tr.innerHTML = `
      <td>${row.label}</td>
      <td class="num">${ci}</td>
      <td class="num">${row.rps}</td>
      <td class="num">${row.logLoss}</td>
      <td>${row.crossesZero ? "Crosses zero" : "Excludes zero"}</td>
    `;
    els.diffTableBody.appendChild(tr);
  });

  // Scoreboard
  els.scoreboardTitle.textContent = `${rawView.label} scoreboard (${rawView.matchesScored.toLocaleString("en-US")} matches)`;
  els.scoreboardBody.innerHTML = "";
  view.scoreboard.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.highlight) tr.className = "is-accent";
    tr.innerHTML = `
      <td>${row.model}</td>
      <td class="num">${row.brier}</td>
      <td class="num col-hide-mobile">${row.rps}</td>
      <td class="num">${row.logLoss}</td>
      <td class="num">${row.accuracy}</td>
    `;
    els.scoreboardBody.appendChild(tr);
  });

  els.scoreboardSource.innerHTML = `Source: <strong>${rawView.source}</strong> and README.md. Reproduce: <span class="mono-cmd">${rawView.command}</span>`;

  // Yearly breakdown if present
  if (rawView.yearly && rawView.yearly.length) {
    els.yearlySection.hidden = false;
    els.yearlyBody.innerHTML = "";
    rawView.yearly.forEach((y) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${y.year}</td>
        <td class="num">${y.n.toLocaleString("en-US")}</td>
        <td class="num">${y.diff}</td>
        <td class="num">${y.vsElo}</td>
      `;
      els.yearlyBody.appendChild(tr);
    });
  } else {
    els.yearlySection.hidden = true;
  }
}

async function init() {
  const resp = await fetch("./data/overview-data.json");
  state.data = await resp.json();

  populateModelFilter(state.data.views[state.viewId]);

  els.sportBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewId = btn.dataset.viewId;
      populateModelFilter(state.data.views[state.viewId]);
      render();
    });
  });

  els.modelSelect.addEventListener("change", () => {
    state.modelFilter = els.modelSelect.value;
    render();
  });

  els.toggleDiffBtn.addEventListener("click", () => {
    state.showDiffTable = !state.showDiffTable;
    render();
  });

  els.diffChartWrap.addEventListener("mouseleave", hideTooltip);

  const ro = new ResizeObserver(() => {
    if (!state.showDiffTable && state.data) {
      renderDotIntervalChart(els.diffChartWrap, getFilteredView(), showTooltip);
    }
  });
  ro.observe(els.diffChartWrap);

  render();
}

init();
