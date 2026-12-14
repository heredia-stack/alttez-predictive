#!/usr/bin/env node
/**
 * Deterministic sample generator for Stage 2 Streaks prototype.
 * Fixed seed = 20261214. Zero external dependencies.
 * Writes explorer/prototype/data/streaks-sample.json.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_PATH = path.resolve(__dirname, "../prototype/data/streaks-sample.json");
const SEED = 20261214;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function longestRuns(outcomes) {
  let maxHit = 0, maxMiss = 0;
  let hitStart = -1, hitEnd = -1;
  let curHit = 0, curMiss = 0, curHitStart = 0;

  outcomes.forEach((hit, idx) => {
    if (hit) {
      if (curHit === 0) curHitStart = idx;
      curHit++;
      curMiss = 0;
      if (curHit > maxHit) {
        maxHit = curHit;
        hitStart = curHitStart;
        hitEnd = idx;
      }
    } else {
      curMiss++;
      curHit = 0;
      if (curMiss > maxMiss) maxMiss = curMiss;
    }
  });
  return { maxHit, maxMiss, hitStart, hitEnd };
}

function simulateNullBand(probs, rng, trials = 2000) {
  const hitMaxes = [];
  const missMaxes = [];
  for (let t = 0; t < trials; t++) {
    let curH = 0, curM = 0, bestH = 0, bestM = 0;
    for (let i = 0; i < probs.length; i++) {
      if (rng() < probs[i]) {
        curH++;
        curM = 0;
        if (curH > bestH) bestH = curH;
      } else {
        curM++;
        curH = 0;
        if (curM > bestM) bestM = curM;
      }
    }
    hitMaxes.push(bestH);
    missMaxes.push(bestM);
  }
  hitMaxes.sort((a, b) => a - b);
  missMaxes.sort((a, b) => a - b);
  const q = (arr, p) => arr[Math.floor((arr.length - 1) * p)];
  return {
    trials,
    hit: { p05: q(hitMaxes, 0.05), p50: q(hitMaxes, 0.50), p95: q(hitMaxes, 0.95) },
    miss: { p05: q(missMaxes, 0.05), p50: q(missMaxes, 0.50), p95: q(missMaxes, 0.95) },
  };
}

function addDays(isoStart, offset) {
  const d = new Date(isoStart + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + offset);
  return d.toISOString().slice(0, 10);
}

function buildDataset(rng, config) {
  const games = [];
  const probs = [];
  const outcomes = [];

  for (let i = 0; i < 60; i++) {
    const tA = config.teams[(i * 7 + Math.floor(rng() * 3)) % config.teams.length];
    let tB = config.teams[(i * 11 + 3 + Math.floor(rng() * 5)) % config.teams.length];
    if (tB === tA) tB = config.teams[(config.teams.indexOf(tA) + 1) % config.teams.length];

    const p = Math.round((config.pMin + rng() * (config.pMax - config.pMin)) * 100) / 100;
    const hit = rng() < p;
    probs.push(p);
    outcomes.push(hit);
    games.push({
      index: i + 1,
      date: addDays(config.startDate, Math.floor(i * config.dayStep)),
      home: tA,
      away: tB,
      predictedProb: p,
      pick: config.pickLabel(tA),
      hit,
    });
  }

  const runs = longestRuns(outcomes);
  const nullBand = simulateNullBand(probs, rng, 2000);
  const meanProb = Math.round((probs.reduce((a, b) => a + b, 0) / probs.length) * 1000) / 1000;
  const hitCount = outcomes.filter(Boolean).length;
  const insideHitBand = runs.maxHit >= nullBand.hit.p05 && runs.maxHit <= nullBand.hit.p95;

  return {
    id: config.id,
    label: config.label,
    modelLabel: config.modelLabel,
    count: games.length,
    hitCount,
    meanProb,
    longestHit: {
      length: runs.maxHit,
      startIndex: runs.hitStart,
      endIndex: runs.hitEnd,
      insideNullBand: insideHitBand,
    },
    longestMiss: {
      length: runs.maxMiss,
      insideNullBand: runs.maxMiss >= nullBand.miss.p05 && runs.maxMiss <= nullBand.miss.p95,
    },
    nullBand,
    games,
    teamRuns: config.teamRuns,
  };
}

const rng = mulberry32(SEED);

const nba = buildDataset(rng, {
  id: "nba",
  label: "NBA MOV Elo + Platt (sample)",
  modelLabel: "MOV Elo + Platt",
  startDate: "2026-01-04",
  dayStep: 0.7,
  pMin: 0.52,
  pMax: 0.82,
  teams: ["BOS", "CLE", "OKC", "DEN", "NYK", "MIN", "DAL", "MIL", "LAL", "GSW", "IND", "MEM"],
  pickLabel: (home) => `${home} win`,
  teamRuns: [
    { team: "OKC (sample)", win: 8, unbeaten: 8, losing: 2 },
    { team: "BOS (sample)", win: 6, unbeaten: 6, losing: 3 },
    { team: "CLE (sample)", win: 5, unbeaten: 5, losing: 2 },
    { team: "NYK (sample)", win: 4, unbeaten: 4, losing: 4 },
  ],
});

const soccer = buildDataset(rng, {
  id: "soccer",
  label: "Soccer Elo ordinal (sample)",
  modelLabel: "Elo ordinal",
  startDate: "2025-09-02",
  dayStep: 1.5,
  pMin: 0.44,
  pMax: 0.78,
  teams: ["Argentina", "Spain", "France", "England", "Brazil", "Colombia", "Germany", "Portugal", "Netherlands", "Japan"],
  pickLabel: (home) => `${home} 1X2 top`,
  teamRuns: [
    { team: "Spain (sample)", win: 6, unbeaten: 11, losing: 1 },
    { team: "Argentina (sample)", win: 5, unbeaten: 9, losing: 2 },
    { team: "Colombia (sample)", win: 4, unbeaten: 8, losing: 2 },
    { team: "Japan (sample)", win: 4, unbeaten: 7, losing: 3 },
  ],
});

const payload = {
  isSyntheticSample: true,
  generator: "explorer/design/make-sample.mjs",
  seed: SEED,
  note: "Sample data for design review only until the real per-game snapshot lands.",
  datasets: { nba, soccer },
};

fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
fs.writeFileSync(OUT_PATH, JSON.stringify(payload, null, 2) + "\n", "utf8");
console.log(`Wrote ${OUT_PATH}`);
console.log(`NBA longest hit: ${nba.longestHit.length} (null ${nba.nullBand.hit.p05}..${nba.nullBand.hit.p95}), longest miss: ${nba.longestMiss.length} (null ${nba.nullBand.miss.p05}..${nba.nullBand.miss.p95})`);
console.log(`Soccer longest hit: ${soccer.longestHit.length} (null ${soccer.nullBand.hit.p05}..${soccer.nullBand.hit.p95}), longest miss: ${soccer.longestMiss.length} (null ${soccer.nullBand.miss.p05}..${soccer.nullBand.miss.p95})`);
