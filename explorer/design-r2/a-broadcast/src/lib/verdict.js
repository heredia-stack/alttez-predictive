/**
 * Shared interval-based verdict helpers for Overview and Streaks headlines.
 */

/**
 * Compare a reference value against [low, high].
 * Returns "below" if value < low, "above" if value > high, or "inside" if low <= value <= high.
 */
export function compareToInterval(value, low, high) {
  if (value < low) return "below";
  if (value > high) return "above";
  return "inside";
}

export function formatDiffHeadline({ leadModel, vsModel, metricName, mean, low, high, scope }) {
  const abs = Math.abs(mean).toFixed(4);
  const zeroPos = compareToInterval(0, low, high);
  if (zeroPos === "above") {
    return `${leadModel} cut ${metricName} error by ${abs} against ${vsModel} ${scope}`;
  }
  if (zeroPos === "below") {
    return `${leadModel} had ${metricName} error ${abs} higher than ${vsModel} ${scope}`;
  }
  return `No measurable ${metricName} difference between ${leadModel} and ${vsModel} ${scope}`;
}

export function formatBandHeadline({ observed, p05, p95, meanProb, modelLabel }) {
  const pos = compareToInterval(observed, p05, p95);
  const relation = pos === "inside" ? "sits inside" : pos === "above" ? "exceeds" : "falls below";
  const pct = Math.round(meanProb * 100);
  return `A ${observed}-game hit run ${relation} the ${p05}-to-${p95} chance band for a ${pct}% ${modelLabel} sample`;
}
