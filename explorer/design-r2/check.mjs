#!/usr/bin/env node
/**
 * Ban-list and performance budget verifier for ALTTEZ Predictive Explorer Round 2.
 * Checks all three built directions (a-broadcast, b-poster, c-brand) and docs.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIRECTIONS = ["a-broadcast", "b-poster", "c-brand"];

const MAX_JS_GZIP_BYTES = 400 * 1024;
const MAX_TOTAL_PAGE_BYTES = 2.5 * 1024 * 1024;

const EMOJI_RE = /\p{Extended_Pictographic}/u;
const BACKDROP_RE = /(?:-webkit-)?backdrop-filter\s*:/i;
const VIOLET_PINK_GRADIENT_RE = /(?:linear|radial|conic)-gradient\([^)]*(?:purple|violet|indigo|magenta|pink|fuchsia|lavender|#[0-9a-f]{3,8}|rgba?\([^)]+\)|hsla?\([^)]+\))/gi;
const LONG_DASH_RE = /[\u2013\u2014]/;
const FILLER_RE = /\b(elevate|seamless|unleash)\b|powered by ai/i;
const SMALL_FONT_RE = /font-size\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(px|rem)/gi;

function isVioletOrPinkHexOrHsl(snippet) {
  if (/(purple|violet|indigo|magenta|pink|fuchsia|lavender)/i.test(snippet)) return true;
  for (const hex of snippet.matchAll(/#([0-9a-f]{6}|[0-9a-f]{3})\b/gi)) {
    let h = hex[1];
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    if (max - min < 20) continue;
    let hue = 0;
    if (max === r) hue = ((g - b) / (max - min)) % 6;
    else if (max === g) hue = (b - r) / (max - min) + 2;
    else hue = (r - g) / (max - min) + 4;
    hue = Math.round(hue * 60);
    if (hue < 0) hue += 360;
    if (hue >= 245 && hue <= 345) return true;
  }
  return false;
}

function walkFiles(dir, exts) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "node_modules" || entry.name === ".git" || entry.name === "shots") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkFiles(full, exts));
    else if (exts.has(path.extname(entry.name).toLowerCase())) out.push(full);
  }
  return out;
}

function checkFileText(filePath, violations) {
  const rel = path.relative(__dirname, filePath);
  const ext = path.extname(filePath).toLowerCase();
  const text = fs.readFileSync(filePath, "utf8");

  if (EMOJI_RE.test(text)) {
    violations.push(`${rel}: contains disallowed emoji character`);
  }
  if (BACKDROP_RE.test(text)) {
    violations.push(`${rel}: contains disallowed backdrop-filter`);
  }
  for (const m of text.matchAll(VIOLET_PINK_GRADIENT_RE)) {
    if (isVioletOrPinkHexOrHsl(m[0])) {
      violations.push(`${rel}: contains disallowed violet/purple/pink gradient (${m[0].slice(0, 60)})`);
    }
  }
  if (ext === ".html" || ext === ".css") {
    for (const m of text.matchAll(SMALL_FONT_RE)) {
      const val = parseFloat(m[1]);
      const unit = m[2].toLowerCase();
      if ((unit === "px" && val < 12) || (unit === "rem" && val < 0.75)) {
        violations.push(`${rel}: font-size ${m[0]} is below 12px floor`);
      }
    }
  }
  if (ext === ".html" || ext === ".md") {
    if (LONG_DASH_RE.test(text)) {
      violations.push(`${rel}: contains long dash (em/en dash) in copy`);
    }
    if (FILLER_RE.test(text)) {
      violations.push(`${rel}: contains banned filler word`);
    }
  }
  if (ext === ".html" || ext === ".css") {
    const externalScriptOrCss = /<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']https?:\/\//gi;
    const cssUrl = /url\(\s*["']?https?:\/\//gi;
    if (externalScriptOrCss.test(text) || cssUrl.test(text)) {
      violations.push(`${rel}: loads external URL at runtime`);
    }
  }
}

function measurePageBudgets(distDir, htmlFile) {
  const htmlPath = path.join(distDir, htmlFile);
  if (!fs.existsSync(htmlPath)) return null;
  const html = fs.readFileSync(htmlPath, "utf8");
  const referenced = new Set();

  for (const m of html.matchAll(/(?:src|href)\s*=\s*["'](\.\/[^"']+|assets\/[^"']+)["']/gi)) {
    referenced.add(m[1].replace(/^\.\//, ""));
  }

  let jsGzipBytes = 0;
  let totalBytes = Buffer.byteLength(html, "utf8");
  let fontBytes = 0;

  for (const relAsset of referenced) {
    const p = path.join(distDir, relAsset);
    if (!fs.existsSync(p)) continue;
    const buf = fs.readFileSync(p);
    totalBytes += buf.length;
    if (relAsset.endsWith(".js")) {
      jsGzipBytes += zlib.gzipSync(buf).length;
    } else if (relAsset.endsWith(".css")) {
      const css = buf.toString("utf8");
      for (const fm of css.matchAll(/url\(\s*["']?([^)"']+)["']?\s*\)/gi)) {
        const fontPath = path.resolve(path.dirname(p), fm[1]);
        if (fs.existsSync(fontPath)) {
          const fbuf = fs.readFileSync(fontPath);
          totalBytes += fbuf.length;
          fontBytes += fbuf.length;
        }
      }
    }
  }

  return {
    jsGzipKB: +(jsGzipBytes / 1024).toFixed(1),
    totalKB: +(totalBytes / 1024).toFixed(1),
    fontKB: +(fontBytes / 1024).toFixed(1),
    hasAbsoluteAssetRef: /(?:src|href)\s*=\s*["']\/assets\//i.test(html),
    pass: jsGzipBytes <= MAX_JS_GZIP_BYTES && totalBytes <= MAX_TOTAL_PAGE_BYTES,
  };
}

function main() {
  const violations = [];
  const docFiles = ["research.md", "comparison.md"]
    .map((f) => path.join(__dirname, f))
    .filter((p) => fs.existsSync(p));
  for (const f of docFiles) checkFileText(f, violations);

  const summary = [];

  for (const dirName of DIRECTIONS) {
    const dirAbs = path.join(__dirname, dirName);
    const srcFiles = walkFiles(path.join(dirAbs, "src"), new Set([".html", ".css", ".js", ".svg"]));
    const rootHtml = walkFiles(dirAbs, new Set([".html"])).filter((p) => !p.includes(`${path.sep}dist${path.sep}`));
    const distDir = path.join(dirAbs, "dist");
    const distFiles = walkFiles(distDir, new Set([".html", ".css", ".js", ".svg"]));

    for (const f of [...srcFiles, ...rootHtml, ...distFiles]) {
      checkFileText(f, violations);
    }

    const overview = measurePageBudgets(distDir, "index.html");
    const streaks = measurePageBudgets(distDir, "streaks.html");
    if (!overview || !streaks) {
      violations.push(`${dirName}: missing built dist/index.html or dist/streaks.html`);
    } else {
      if (overview.hasAbsoluteAssetRef || streaks.hasAbsoluteAssetRef) {
        violations.push(`${dirName}: dist HTML uses root-absolute /assets/ instead of relative ./assets/`);
      }
      if (!overview.pass) violations.push(`${dirName} overview exceeds budget`);
      if (!streaks.pass) violations.push(`${dirName} streaks exceeds budget`);
    }

    const metricsPath = path.join(dirAbs, "shots", "metrics.json");
    let perf = null;
    if (fs.existsSync(metricsPath)) {
      const m = JSON.parse(fs.readFileSync(metricsPath, "utf8"));
      perf = {
        overviewFcpMs: m.pages?.overview?.perf?.fcpMs ?? null,
        overviewLcpMs: m.pages?.overview?.perf?.lcpMs ?? null,
        streaksFcpMs: m.pages?.streaks?.perf?.fcpMs ?? null,
        streaksLcpMs: m.pages?.streaks?.perf?.lcpMs ?? null,
      };
    }

    summary.push({ direction: dirName, overview, streaks, perf });
  }

  console.log("=== ALTTEZ Explorer Round 2 Check ===");
  for (const row of summary) {
    console.log(`\n[${row.direction}]`);
    if (row.overview) {
      console.log(`  Overview: JS gzip ${row.overview.jsGzipKB} KB / 400 KB | Total ${row.overview.totalKB} KB / 2560 KB | Fonts ${row.overview.fontKB} KB`);
    }
    if (row.streaks) {
      console.log(`  Streaks : JS gzip ${row.streaks.jsGzipKB} KB / 400 KB | Total ${row.streaks.totalKB} KB / 2560 KB | Fonts ${row.streaks.fontKB} KB`);
    }
    if (row.perf) {
      console.log(`  Mobile (390px, 4x CPU, Slow 4G): Overview FCP ${row.perf.overviewFcpMs}ms LCP ${row.perf.overviewLcpMs}ms | Streaks FCP ${row.perf.streaksFcpMs}ms LCP ${row.perf.streaksLcpMs}ms`);
    }
  }

  if (violations.length > 0) {
    console.error("\nVIOLATIONS FOUND:");
    for (const v of violations) console.error("  - " + v);
    process.exit(1);
  }
  console.log("\nALL BAN-LIST AND BUDGET CHECKS PASSED.");
}

main();
