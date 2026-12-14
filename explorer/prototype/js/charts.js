/**
 * Hand-written responsive SVG chart renderers for ALTTEZ Predictive Explorer.
 * Every SVG sets viewBox 1:1 to container CSS pixels (data-responsive-svg="true")
 * so axis ticks render at >= 12px and row labels at 16px across 320..1440 px.
 */

const NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = text;
  return el;
}

function formatSigned(v) {
  return (v > 0 ? "+" : "") + v.toFixed(4);
}

function niceTicks(min, max, count) {
  const span = max - min;
  const rawStep = span / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step = mag;
  if (norm > 2.5) step = 5 * mag;
  else if (norm > 1.2) step = 2 * mag;

  const ticks = [];
  const start = Math.ceil(min / step) * step;
  for (let t = start; t <= max + step * 0.001; t += step) {
    ticks.push(Math.round(t * 10000) / 10000);
  }
  if (!ticks.some((t) => Math.abs(t) < 1e-6) && min <= 0 && max >= 0) {
    ticks.push(0);
    ticks.sort((a, b) => a - b);
  }
  return ticks;
}

function pointColor(row) {
  if (row.role === "accent") return "var(--color-accent)";
  if (row.role === "market") return "var(--data-market)";
  if (row.crossesZero) return "var(--color-surface)";
  return "var(--data-model)";
}

/**
 * Paired difference dot-and-interval plot.
 * Desktop (>= 680px): 3-column layout (label | track | tabular CI).
 * Mobile (< 680px): stacked rows sharing a 0.000 vertical reference rule.
 */
export function renderDotIntervalChart(container, data, onSelect) {
  const width = Math.max(280, Math.floor(container.clientWidth || 800));
  const stacked = width < 680;
  const rows = data.comparisons;
  const [minD, maxD] = data.domain;

  container.innerHTML = "";
  if (!rows.length) return;

  let plotLeft, plotRight, rowH, topPad, bottomPad;
  if (stacked) {
    plotLeft = 12;
    plotRight = width - 12;
    rowH = 66;
    topPad = 28;
    bottomPad = 36;
  } else {
    const labelW = Math.min(250, Math.floor(width * 0.27));
    const ciW = Math.min(230, Math.floor(width * 0.25));
    plotLeft = labelW + 16;
    plotRight = width - ciW - 16;
    rowH = 54;
    topPad = 32;
    bottomPad = 40;
  }

  const height = topPad + rows.length * rowH + bottomPad;
  const xOf = (v) => plotLeft + ((v - minD) / (maxD - minD)) * (plotRight - plotLeft);
  const xZero = xOf(0);

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: "img",
    "data-responsive-svg": "true",
    "aria-label": `${data.label} paired ${data.metricName} differences with 95% intervals`,
  });

  // 0.000 vertical reference rule
  const axisBottom = topPad + rows.length * rowH;
  svg.appendChild(
    svgEl("line", {
      x1: xZero,
      y1: 20,
      x2: xZero,
      y2: axisBottom,
      stroke: "var(--color-grey-mid)",
      "stroke-width": "1.5",
      "stroke-dasharray": "4 3",
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: xZero > plotRight - 64 ? plotRight : Math.max(xZero, plotLeft + 56),
        y: 14,
        "text-anchor": xZero > plotRight - 64 ? "end" : "middle",
        fill: "var(--color-grey-strong)",
        "font-family": "var(--font-body)",
        "font-size": "12px",
      },
      "0.000 (no difference)"
    )
  );

  // Horizontal axis line & ticks
  svg.appendChild(
    svgEl("line", {
      x1: plotLeft,
      y1: axisBottom,
      x2: plotRight,
      y2: axisBottom,
      stroke: "var(--color-border)",
      "stroke-width": "1",
    })
  );

  const ticks = niceTicks(minD, maxD, stacked ? 4 : 6);
  ticks.forEach((t) => {
    const tx = xOf(t);
    svg.appendChild(
      svgEl("line", {
        x1: tx,
        y1: axisBottom,
        x2: tx,
        y2: axisBottom + 5,
        stroke: "var(--color-grey-mid)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: tx,
          y: axisBottom + 20,
          "text-anchor": "middle",
          fill: "var(--color-grey-strong)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
          style: "font-variant-numeric: tabular-nums;",
        },
        t === 0 ? "0.00" : (t > 0 ? "+" : "") + t.toFixed(2)
      )
    );
  });

  svg.appendChild(
    svgEl(
      "text",
      {
        x: plotLeft,
        y: height - 4,
        fill: "var(--color-grey-strong)",
        "font-family": "var(--font-body)",
        "font-size": "12px",
      },
      `<- Better (${data.metricName} diff)`
    )
  );

  // Rows
  rows.forEach((row, idx) => {
    const rowTop = topPad + idx * rowH;
    const g = svgEl("g", {
      tabindex: "0",
      role: "button",
      "aria-label": `${row.label}: ${formatSigned(row.mean)} [${formatSigned(row.low)}, ${formatSigned(row.high)}]`,
      style: "cursor: pointer;",
    });

    const ciText = `${formatSigned(row.mean)} [${formatSigned(row.low)}, ${formatSigned(row.high)}]`;
    let markY;

    if (stacked) {
      g.appendChild(
        svgEl("rect", {
          x: 0,
          y: rowTop,
          width,
          height: rowH,
          fill: "transparent",
        })
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: plotLeft,
            y: rowTop + 18,
            fill: "var(--color-ink)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            "font-weight": row.role === "accent" ? "600" : "500",
          },
          row.label
        )
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: plotLeft,
            y: rowTop + 36,
            fill: "var(--color-grey-strong)",
            "font-family": "var(--font-body)",
            "font-size": "12px",
            style: "font-variant-numeric: tabular-nums;",
          },
          ciText
        )
      );
      markY = rowTop + 52;
    } else {
      g.appendChild(
        svgEl("rect", {
          x: 0,
          y: rowTop,
          width,
          height: rowH,
          fill: "transparent",
        })
      );
      g.appendChild(
        svgEl("line", {
          x1: 0,
          y1: rowTop + rowH,
          x2: width,
          y2: rowTop + rowH,
          stroke: "var(--color-border)",
          "stroke-width": "1",
        })
      );
      markY = rowTop + Math.round(rowH / 2);

      g.appendChild(
        svgEl(
          "text",
          {
            x: 0,
            y: markY + 5,
            fill: "var(--color-ink)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            "font-weight": row.role === "accent" ? "600" : "400",
          },
          row.label
        )
      );

      g.appendChild(
        svgEl(
          "text",
          {
            x: width,
            y: markY + 5,
            "text-anchor": "end",
            fill: row.role === "accent" ? "var(--color-ink)" : "var(--color-grey-strong)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            "font-weight": row.role === "accent" ? "600" : "400",
            style: "font-variant-numeric: tabular-nums;",
          },
          ciText
        )
      );
    }

    const xLo = xOf(row.low);
    const xHi = xOf(row.high);
    const xM = xOf(row.mean);
    const strokeCol = row.role === "accent" ? "var(--color-accent)" : "var(--data-uncertainty)";

    // Whisker + end caps
    g.appendChild(
      svgEl("line", {
        x1: xLo,
        y1: markY,
        x2: xHi,
        y2: markY,
        stroke: strokeCol,
        "stroke-width": "2",
      })
    );
    g.appendChild(
      svgEl("line", {
        x1: xLo,
        y1: markY - 5,
        x2: xLo,
        y2: markY + 5,
        stroke: strokeCol,
        "stroke-width": "1.5",
      })
    );
    g.appendChild(
      svgEl("line", {
        x1: xHi,
        y1: markY - 5,
        x2: xHi,
        y2: markY + 5,
        stroke: strokeCol,
        "stroke-width": "1.5",
      })
    );

    if (row.role === "market") {
      // Diamond mark for market-linked series
      g.appendChild(
        svgEl("polygon", {
          points: `${xM},${markY - 6} ${xM + 6},${markY} ${xM},${markY + 6} ${xM - 6},${markY}`,
          fill: row.crossesZero ? "var(--color-surface)" : "var(--data-market)",
          stroke: "var(--data-market)",
          "stroke-width": "2",
        })
      );
    } else {
      g.appendChild(
        svgEl("circle", {
          cx: xM,
          cy: markY,
          r: row.role === "accent" ? "6" : "5",
          fill: pointColor(row),
          stroke: row.crossesZero ? "var(--data-baseline)" : "none",
          "stroke-width": row.crossesZero ? "2" : "0",
        })
      );
    }

    if (row.annotation && !stacked) {
      const annCenter = (xLo + xHi) / 2;
      const clampedX = Math.min(Math.max(annCenter, plotLeft + 48), plotRight - 48);
      const nearZero = Math.abs(clampedX - xZero) < 58;
      const finalX = nearZero ? (xM <= xZero ? xZero - 10 : xZero + 10) : clampedX;
      const anchor = nearZero ? (xM <= xZero ? "end" : "start") : "middle";
      g.appendChild(
        svgEl(
          "text",
          {
            x: finalX,
            y: markY - 12,
            "text-anchor": anchor,
            fill: "var(--color-accent)",
            "font-family": "var(--font-body)",
            "font-size": "12px",
            "font-weight": "600",
          },
          row.annotation
        )
      );
    }

    const trigger = (evt) => onSelect(row, evt);
    g.addEventListener("mouseenter", trigger);
    g.addEventListener("focus", trigger);
    g.addEventListener("click", trigger);
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        trigger(e);
      }
    });

    svg.appendChild(g);
  });

  container.appendChild(svg);
}

/**
 * Per-game hit-and-miss strip across all 60 games.
 * Desktop (>= 640px): single 60-game full-width row.
 * Mobile (< 640px): two 30-game full-width rows so bars remain >= 6px wide.
 * Supports roving-tabindex keyboard navigation (ArrowLeft, ArrowRight, Home, End).
 */
export function renderStreakStrip(container, dataset, activeIndex, onFocusGame) {
  const width = Math.max(280, Math.floor(container.clientWidth || 800));
  const games = dataset.games;
  const twoRows = width < 640;
  const rows = twoRows ? [games.slice(0, 30), games.slice(30, 60)] : [games];

  const leftPad = 44; // Space for direct "Hit" and "Miss" labels
  const rightPad = 8;
  const plotW = width - leftPad - rightPad;
  const rowHeight = twoRows ? 132 : 164;
  const height = rows.length * rowHeight + 16;

  container.innerHTML = "";
  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: "group",
    "data-responsive-svg": "true",
    "aria-label": `${dataset.label}: 60-game hit and miss strip`,
  });

  const barEls = new Array(games.length);

  rows.forEach((slice, rIdx) => {
    const rowTop = rIdx * rowHeight + 8;
    const centerY = rowTop + Math.round(rowHeight * 0.54);
    const maxBarH = Math.round(rowHeight * 0.34);
    const step = plotW / slice.length;
    const barW = Math.max(4, Math.floor(step * 0.72));

    // Direct "Hit" and "Miss" labels at left end
    svg.appendChild(
      svgEl(
        "text",
        {
          x: 0,
          y: centerY - 10,
          fill: "var(--data-hit)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
          "font-weight": "600",
        },
        "Hit"
      )
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: 0,
          y: centerY + 18,
          fill: "var(--color-ink)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
          "font-weight": "600",
        },
        "Miss"
      )
    );

    // Centerline
    svg.appendChild(
      svgEl("line", {
        x1: leftPad,
        y1: centerY,
        x2: width - rightPad,
        y2: centerY,
        stroke: "var(--color-grey-mid)",
        "stroke-width": "1",
      })
    );

    // Longest hit run bracket if inside this row
    const lh = dataset.longestHit;
    const rowStartIdx = rIdx * 30;
    const rowEndIdx = rowStartIdx + slice.length - 1;
    if (lh.length > 0 && lh.startIndex <= rowEndIdx && lh.endIndex >= rowStartIdx) {
      const localStart = Math.max(0, lh.startIndex - rowStartIdx);
      const localEnd = Math.min(slice.length - 1, lh.endIndex - rowStartIdx);
      const bx1 = leftPad + localStart * step;
      const bx2 = leftPad + localEnd * step + barW;
      const by = rowTop + 18;
      svg.appendChild(
        svgEl("polyline", {
          points: `${bx1},${by + 6} ${bx1},${by} ${bx2},${by} ${bx2},${by + 6}`,
          fill: "none",
          stroke: "var(--color-accent)",
          "stroke-width": "2",
        })
      );
      if (lh.startIndex >= rowStartIdx) {
        svg.appendChild(
          svgEl(
            "text",
            {
              x: Math.min(Math.max((bx1 + bx2) / 2, leftPad + 48), width - 52),
              y: by - 4,
              "text-anchor": "middle",
              fill: "var(--color-accent)",
              "font-family": "var(--font-body)",
              "font-size": "12px",
              "font-weight": "600",
            },
            `Longest: ${lh.length} hits`
          )
        );
      }
    }

    // Bars
    slice.forEach((game, i) => {
      const globalIdx = game.index - 1;
      const x = leftPad + i * step;
      const barH = Math.max(10, Math.round(game.predictedProb * maxBarH));
      const y = game.hit ? centerY - barH : centerY;

      const g = svgEl("g", {
        tabindex: globalIdx === activeIndex ? "0" : "-1",
        role: "button",
        "aria-label": `Game ${game.index}, ${game.date}, ${game.home} vs ${game.away}, predicted ${Math.round(game.predictedProb * 100)}%, ${game.hit ? "Hit" : "Miss"}`,
        style: "cursor: pointer;",
      });

      // Invisible hit target at least 44px tall
      g.appendChild(
        svgEl("rect", {
          x: x - 1,
          y: centerY - maxBarH - 4,
          width: Math.max(barW + 2, 10),
          height: maxBarH * 2 + 8,
          fill: "transparent",
        })
      );

      g.appendChild(
        svgEl("rect", {
          x,
          y,
          width: barW,
          height: barH,
          rx: "1",
          fill: game.hit ? "var(--data-hit)" : "var(--color-surface)",
          stroke: game.hit
            ? (globalIdx === activeIndex ? "var(--color-ink)" : "none")
            : "var(--data-miss)",
          "stroke-width": game.hit ? (globalIdx === activeIndex ? "2" : "0") : "1.5",
        })
      );

      if (globalIdx === activeIndex) {
        g.appendChild(
          svgEl("rect", {
            x: x - 2,
            y: y - 2,
            width: barW + 4,
            height: barH + 4,
            fill: "none",
            stroke: "var(--color-ink)",
            "stroke-width": "2",
          })
        );
      }

      const select = (evt, moveFocus = false) => {
        onFocusGame(globalIdx, evt, moveFocus);
      };

      g.addEventListener("mouseenter", (e) => select(e, false));
      g.addEventListener("focus", (e) => select(e, false));
      g.addEventListener("click", (e) => select(e, true));
      g.addEventListener("keydown", (e) => {
        let next = null;
        if (e.key === "ArrowRight") next = Math.min(games.length - 1, globalIdx + 1);
        else if (e.key === "ArrowLeft") next = Math.max(0, globalIdx - 1);
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = games.length - 1;
        if (next !== null) {
          e.preventDefault();
          onFocusGame(next, e, true);
        }
      });

      barEls[globalIdx] = g;
      svg.appendChild(g);
    });

    // Edge game index labels
    const firstG = slice[0].index;
    const lastG = slice[slice.length - 1].index;
    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad,
          y: rowTop + rowHeight - 4,
          fill: "var(--color-grey-strong)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
        },
        `Game ${firstG}`
      )
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: width - rightPad,
          y: rowTop + rowHeight - 4,
          "text-anchor": "end",
          fill: "var(--color-grey-strong)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
        },
        `Game ${lastG}`
      )
    );
  });

  container.appendChild(svg);
  return barEls;
}

/**
 * Null-band comparison chart: observed longest hit/miss streaks vs 5th-95th pct chance band.
 */
export function renderNullBandChart(container, dataset) {
  const width = Math.max(280, Math.floor(container.clientWidth || 700));
  const stacked = width < 600;
  const maxVal = Math.max(16, dataset.nullBand.hit.p95 + 3, dataset.longestHit.length + 3);
  const leftPad = stacked ? 12 : 200;
  const rightPad = stacked ? 12 : 160;
  const plotW = width - leftPad - rightPad;
  const rowH = stacked ? 68 : 48;
  const topPad = 16;
  const height = topPad + 2 * rowH + 34;

  const xOf = (v) => leftPad + (v / maxVal) * plotW;

  container.innerHTML = "";
  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: "img",
    "data-responsive-svg": "true",
    "aria-label": "Observed longest hit and miss runs against simulated chance null band",
  });

  const rows = [
    {
      label: "Longest hit streak",
      observed: dataset.longestHit.length,
      band: dataset.nullBand.hit,
      filled: true,
    },
    {
      label: "Longest miss streak",
      observed: dataset.longestMiss.length,
      band: dataset.nullBand.miss,
      filled: false,
    },
  ];

  const axisY = topPad + 2 * rowH;
  svg.appendChild(
    svgEl("line", {
      x1: leftPad,
      y1: axisY,
      x2: width - rightPad,
      y2: axisY,
      stroke: "var(--color-border)",
      "stroke-width": "1",
    })
  );

  for (let t = 0; t <= maxVal; t += 5) {
    const tx = xOf(t);
    svg.appendChild(
      svgEl("line", {
        x1: tx,
        y1: axisY,
        x2: tx,
        y2: axisY + 5,
        stroke: "var(--color-grey-mid)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: tx,
          y: axisY + 20,
          "text-anchor": "middle",
          fill: "var(--color-grey-strong)",
          "font-family": "var(--font-body)",
          "font-size": "12px",
        },
        String(t)
      )
    );
  }

  rows.forEach((r, idx) => {
    const rTop = topPad + idx * rowH;
    const bx = xOf(r.band.p05);
    const bw = Math.max(8, xOf(r.band.p95) - bx);
    const ox = xOf(r.observed);
    const summary = `${r.observed} (null ${r.band.p05} to ${r.band.p95})`;
    let bandY;

    if (stacked) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x: leftPad,
            y: rTop + 18,
            fill: "var(--color-ink)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            "font-weight": "600",
          },
          `${r.label}: ${summary}`
        )
      );
      bandY = rTop + 34;
    } else {
      bandY = rTop + 12;
      svg.appendChild(
        svgEl(
          "text",
          {
            x: 0,
            y: bandY + 16,
            fill: "var(--color-ink)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            "font-weight": "500",
          },
          r.label
        )
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: width,
            y: bandY + 16,
            "text-anchor": "end",
            fill: "var(--color-grey-strong)",
            "font-family": "var(--font-body)",
            "font-size": "16px",
            style: "font-variant-numeric: tabular-nums;",
          },
          summary
        )
      );
    }

    svg.appendChild(
      svgEl("rect", {
        x: bx,
        y: bandY,
        width: bw,
        height: 22,
        fill: "var(--data-null-band)",
        stroke: "var(--color-grey-mid)",
        "stroke-width": "1",
        "stroke-dasharray": "3 3",
      })
    );

    svg.appendChild(
      svgEl("circle", {
        cx: ox,
        cy: bandY + 11,
        r: "6",
        fill: r.filled ? "var(--color-accent)" : "var(--color-surface)",
        stroke: r.filled ? "none" : "var(--color-ink)",
        "stroke-width": r.filled ? "0" : "2",
      })
    );
  });

  container.appendChild(svg);
}
