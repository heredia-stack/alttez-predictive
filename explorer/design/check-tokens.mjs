#!/usr/bin/env node
/**
 * Zero-dependency token & ban-list checker for ALTTEZ Predictive Explorer.
 * Usage:
 *   node explorer/design/check-tokens.mjs --fixtures
 *   node explorer/design/check-tokens.mjs <file-or-dir> [...]
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const TOKENS_PATH = path.join(__dirname, "tokens.json");
const tokens = JSON.parse(fs.readFileSync(TOKENS_PATH, "utf8"));

const ALLOWED_EXTS = new Set([".html", ".css", ".svg"]);
const CDN_HOSTS = [
  "fonts.googleapis.com",
  "fonts.gstatic.com",
  "cdn.jsdelivr.net",
  "unpkg.com",
  "cdnjs.",
  "esm.sh",
  "cdn.tailwindcss.com",
  "ajax.googleapis.com",
];

const VALID_COLOR_VARS = new Set([
  "--color-canvas",
  "--color-surface",
  "--color-ink",
  "--color-accent",
  "--color-on-accent",
  "--color-grey-strong",
  "--color-grey-mid",
  "--color-grey-soft",
  "--color-border",
  "--data-model",
  "--data-baseline",
  "--data-market",
  "--data-uncertainty",
  "--data-hit",
  "--data-miss",
  "--data-null-band",
  "--data-accent",
]);
const VALID_FONT_VARS = new Set(["--font-display", "--font-body", "--font-mono"]);
const VALID_SIZE_VARS = new Set(["--text-xs", "--text-sm", "--text-md", "--text-lg", "--text-xl"]);
const VALID_SPACE_VARS = new Set(Object.keys(tokens.spacing).map((k) => `--space-${k}`));
const VALID_RADIUS_VARS = new Set(["--radius-none", "--radius-sm", "--radius-md"]);
const VALID_SHADOW_VARS = new Set(["--shadow-none", "--shadow-tooltip"]);

const ALLOWED_FAMILIES = new Set(
  tokens.typography.allowedFamilyNames.map((f) => f.toLowerCase())
);
const ALLOWED_SIZE_LITERALS = new Set(
  Object.values(tokens.typography.sizes).flatMap((s) => [`${s.px}px`, s.rem])
);
const SIZE_VAR_PX = {
  "--text-xs": 12,
  "--text-sm": 16,
  "--text-md": 20,
  "--text-lg": 28,
  "--text-xl": 40,
};
const ALLOWED_SPACE_PX = new Set([
  0,
  ...Object.values(tokens.spacing).map((v) => parseFloat(v)),
]);
const ALLOWED_RADIUS_PX = new Set([
  0,
  ...Object.values(tokens.radii).map((v) => parseFloat(v)),
]);

function collectFiles(targets) {
  const out = [];
  for (const target of targets) {
    const abs = path.resolve(target);
    if (!fs.existsSync(abs)) {
      throw new Error(`Path not found: ${target}`);
    }
    const stat = fs.statSync(abs);
    if (stat.isDirectory()) {
      for (const entry of fs.readdirSync(abs, { withFileTypes: true })) {
        if (entry.name === "node_modules" || entry.name === ".git") continue;
        out.push(...collectFiles([path.join(abs, entry.name)]));
      }
    } else if (ALLOWED_EXTS.has(path.extname(abs).toLowerCase())) {
      if (path.basename(abs) === "tokens.css") continue;
      out.push(abs);
    }
  }
  return out;
}

function addViolation(violations, file, line, rule, detail) {
  violations.push({ file, line, rule, detail });
}

function checkColorValue(val, file, lineNum, violations) {
  const cleaned = val.trim();
  if (!cleaned) return;
  if (/^(none|transparent|currentcolor|inherit|initial|unset)$/i.test(cleaned)) return;

  for (const m of cleaned.matchAll(/var\(\s*(--[\w-]+)\s*\)/g)) {
    const v = m[1];
    if ((v.startsWith("--color-") || v.startsWith("--data-")) && !VALID_COLOR_VARS.has(v)) {
      addViolation(violations, file, lineNum, "color-token", `Unknown color variable ${v}`);
    }
  }

  const stripped = cleaned.replace(/var\([^)]+\)/g, "");
  if (/(#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla|oklch)\s*\()/i.test(stripped)) {
    addViolation(violations, file, lineNum, "color-token", `Raw color literal in "${cleaned}"`);
  }
}

function checkProperty(prop, rawVal, file, lineNum, violations) {
  const p = prop.toLowerCase().trim();
  const val = rawVal.replace(/!important/gi, "").trim();
  if (!val) return;

  if (p === "backdrop-filter" || p === "-webkit-backdrop-filter") {
    addViolation(violations, file, lineNum, "no-backdrop-filter", `Disallowed ${p}: ${val}`);
    return;
  }

  if (/(linear|radial|conic|repeating-linear|repeating-radial)-gradient\s*\(/i.test(val)) {
    addViolation(violations, file, lineNum, "no-gradient", `Gradient found in ${p}`);
  }

  if (
    p === "color" ||
    p === "background" ||
    p === "background-color" ||
    p === "border-color" ||
    p === "outline-color" ||
    p === "fill" ||
    p === "stroke" ||
    p === "stop-color" ||
    /^border(?:-(?:top|right|bottom|left))?$/.test(p) ||
    p === "outline"
  ) {
    if (/#0{3}(?:0{3})?\b/i.test(val) || /\brgba?\(\s*0\s*,\s*0\s*,\s*0\b/i.test(val) || /\bblack\b/i.test(val)) {
      addViolation(violations, file, lineNum, "no-pure-black", `Pure black in ${p}: ${val}`);
    }
    checkColorValue(val, file, lineNum, violations);
    return;
  }

  if (p === "font-family") {
    const varMatch = val.match(/^var\(\s*(--[\w-]+)\s*\)$/);
    if (varMatch) {
      if (!VALID_FONT_VARS.has(varMatch[1])) {
        addViolation(violations, file, lineNum, "font-family-token", `Unknown font var ${varMatch[1]}`);
      }
      return;
    }
    for (const part of val.split(",")) {
      const fam = part.trim().replace(/^["']|["']$/g, "").toLowerCase();
      if (fam && !ALLOWED_FAMILIES.has(fam)) {
        addViolation(violations, file, lineNum, "font-family-token", `Disallowed font-family "${fam}"`);
      }
    }
    return;
  }

  if (p === "font-size") {
    if (val === "inherit") return;
    const varMatch = val.match(/^var\(\s*(--[\w-]+)\s*\)$/);
    if (varMatch) {
      if (!VALID_SIZE_VARS.has(varMatch[1])) {
        addViolation(violations, file, lineNum, "font-size-token", `Unknown font-size var ${varMatch[1]}`);
      }
      return;
    }
    if (!ALLOWED_SIZE_LITERALS.has(val.toLowerCase())) {
      addViolation(violations, file, lineNum, "font-size-token", `Off-scale font-size "${val}"`);
    }
    return;
  }

  if (/^(margin|padding)(?:-(?:top|right|bottom|left))?$/.test(p) || /^(?:row-|column-)?gap$/.test(p)) {
    for (const m of val.matchAll(/var\(\s*(--[\w-]+)\s*\)/g)) {
      if (!VALID_SPACE_VARS.has(m[1])) {
        addViolation(violations, file, lineNum, "spacing-token", `Unknown spacing var ${m[1]}`);
      }
    }
    const stripped = val.replace(/var\([^)]+\)/g, "");
    for (const tok of stripped.split(/\s+/).filter(Boolean)) {
      if (/^(0|auto|inherit|initial)$/i.test(tok) || /(%|ch|vw|vh)$/.test(tok)) continue;
      const m = tok.match(/^(-?\d*\.?\d+)(px|rem)$/);
      if (!m) {
        addViolation(violations, file, lineNum, "spacing-token", `Unrecognized spacing "${tok}" in ${p}`);
        continue;
      }
      const px = m[2] === "rem" ? parseFloat(m[1]) * 16 : parseFloat(m[1]);
      if (!ALLOWED_SPACE_PX.has(Math.abs(px))) {
        addViolation(violations, file, lineNum, "spacing-token", `Off-scale spacing "${tok}" in ${p}`);
      }
    }
    return;
  }

  if (p === "border-radius") {
    for (const m of val.matchAll(/var\(\s*(--[\w-]+)\s*\)/g)) {
      if (!VALID_RADIUS_VARS.has(m[1])) {
        addViolation(violations, file, lineNum, "radius-token", `Unknown radius var ${m[1]}`);
      }
    }
    const stripped = val.replace(/var\([^)]+\)/g, "");
    for (const tok of stripped.split(/\s+/).filter(Boolean)) {
      if (tok === "0" || tok === "inherit") continue;
      const m = tok.match(/^(\d*\.?\d+)(px|rem|%)$/);
      if (!m || m[2] === "%") {
        addViolation(violations, file, lineNum, "radius-token", `Disallowed border-radius "${tok}"`);
        continue;
      }
      const px = m[2] === "rem" ? parseFloat(m[1]) * 16 : parseFloat(m[1]);
      if (!ALLOWED_RADIUS_PX.has(px) || px > 4) {
        addViolation(violations, file, lineNum, "radius-token", `Off-scale border-radius "${tok}" (max 4px)`);
      }
    }
    return;
  }

  if (p === "box-shadow" || p === "text-shadow" || (p === "filter" && /drop-shadow/i.test(val))) {
    if (val === "none") return;
    const varMatch = val.match(/^var\(\s*(--[\w-]+)\s*\)$/);
    if (varMatch && VALID_SHADOW_VARS.has(varMatch[1])) return;
    addViolation(violations, file, lineNum, "shadow-token", `Disallowed shadow in ${p}: ${val}`);
  }
}

export function checkFile(absPath, rootDir = process.cwd()) {
  const rel = path.relative(rootDir, absPath).replace(/\\/g, "/");
  const lines = fs.readFileSync(absPath, "utf8").split(/\r?\n/);
  const violations = [];
  const ext = path.extname(absPath).toLowerCase();
  const isCss = ext === ".css";
  const isFontsCss = path.basename(absPath) === "fonts.css";
  const fullText = fs.readFileSync(absPath, "utf8");
  let inStyleBlock = isCss;
  let inFontFace = false;

  // Estimate container width for static SVG viewBox scaling checks
  const is1440 = fullText.includes('class="frame-1440"');
  const is390 = fullText.includes('class="frame-390"');
  let activeGridCols = 1;
  let activeSvg = null;

  lines.forEach((line, idx) => {
    const lineNum = idx + 1;

    if (isFontsCss) {
      if (/@font-face\b/i.test(line)) inFontFace = true;
    }

    if (/\p{Extended_Pictographic}/u.test(line)) {
      addViolation(violations, rel, lineNum, "no-emoji", "Emoji character detected");
    }

    if (/<(?:linearGradient|radialGradient)\b/i.test(line) || /(linear|radial|conic)-gradient\s*\(/i.test(line)) {
      addViolation(violations, rel, lineNum, "no-gradient", "Gradient element or function detected");
    }

    if (/#0{3}(?:0{3})?\b/i.test(line) || /\brgba?\(\s*0\s*,\s*0\s*,\s*0\b/i.test(line)) {
      addViolation(violations, rel, lineNum, "no-pure-black", "Pure black color literal detected");
    }

    // External URLs in assets, stylesheets, @import, url(), or CDN links
    if (/@import\b/i.test(line) && /(?:https?:)?\/\//i.test(line)) {
      addViolation(violations, rel, lineNum, "no-external-asset", "External @import is forbidden");
    }
    for (const m of line.matchAll(/\bsrc\s*=\s*["']([^"']+)["']/gi)) {
      if (/^(?:https?:)?\/\//i.test(m[1])) {
        addViolation(violations, rel, lineNum, "no-external-asset", `External src "${m[1]}"`);
      }
    }
    for (const m of line.matchAll(/<link\b[^>]*\bhref\s*=\s*["']([^"']+)["']/gi)) {
      if (/^(?:https?:)?\/\//i.test(m[1])) {
        addViolation(violations, rel, lineNum, "no-external-asset", `External <link> href "${m[1]}"`);
      }
    }
    for (const m of line.matchAll(/\burl\(\s*["']?([^"')]+)["']?\s*\)/gi)) {
      if (/^(?:https?:)?\/\//i.test(m[1])) {
        addViolation(violations, rel, lineNum, "no-external-asset", `External CSS url("${m[1]}")`);
      }
    }
    for (const m of line.matchAll(/\bhref\s*=\s*["']([^"']+)["']/gi)) {
      if (CDN_HOSTS.some((host) => m[1].toLowerCase().includes(host))) {
        addViolation(violations, rel, lineNum, "no-external-asset", `CDN href "${m[1]}"`);
      }
    }

    // Track grid context and SVG viewBox for effective SVG text size check
    const gridMatch = line.match(/class="[^"]*\bgrid-(2|3|4)\b/);
    if (gridMatch) activeGridCols = parseInt(gridMatch[1], 10);
    if (/<\/section>/i.test(line)) activeGridCols = 1;

    const svgOpen = line.match(/<svg\b([^>]*)>/i);
    if (svgOpen) {
      const attrs = svgOpen[1];
      const responsive = /data-responsive-svg\s*=\s*["']true["']/i.test(attrs);
      const vb = attrs.match(/viewBox\s*=\s*["']\s*[\d.-]+\s+[\d.-]+\s+([\d.]+)\s+[\d.]+\s*["']/i);
      const containerW = is1440
        ? (activeGridCols === 2 ? 528 : activeGridCols === 3 ? 344 : activeGridCols === 4 ? 252 : 1104)
        : is390
        ? 358
        : 288;
      activeSvg = {
        responsive,
        viewBoxW: vb ? parseFloat(vb[1]) : null,
        containerW,
      };
    }

    if (activeSvg && /<(?:text|tspan)\b/i.test(line)) {
      let basePx = 12; // default .svg-label uses --text-xs (12px)
      if (/svg-label-strong/.test(line)) basePx = 16;
      const fsAttr = line.match(/\bfont-size\s*=\s*["']([^"']+)["']/i);
      const fsStyle = line.match(/\bfont-size\s*:\s*([^;"']+)/i);
      const rawFs = (fsAttr ? fsAttr[1] : fsStyle ? fsStyle[1] : "").trim();
      if (rawFs) {
        const varM = rawFs.match(/^var\(\s*(--[\w-]+)\s*\)$/);
        if (varM && SIZE_VAR_PX[varM[1]]) {
          basePx = SIZE_VAR_PX[varM[1]];
        } else if (/^[\d.]+px$/i.test(rawFs)) {
          basePx = parseFloat(rawFs);
        } else if (/^[\d.]+rem$/i.test(rawFs)) {
          basePx = parseFloat(rawFs) * 16;
        } else if (/^[\d.]+$/.test(rawFs)) {
          basePx = parseFloat(rawFs);
        }
      }
      if (basePx < 12) {
        addViolation(violations, rel, lineNum, "svg-min-text", `SVG text font-size ${basePx}px is below 12px minimum`);
      } else if (!activeSvg.responsive && activeSvg.viewBoxW) {
        const effectivePx = basePx * Math.min(1, activeSvg.containerW / activeSvg.viewBoxW);
        if (effectivePx < 11.95) {
          addViolation(
            violations,
            rel,
            lineNum,
            "svg-min-text",
            `SVG text scales to ${effectivePx.toFixed(1)}px (< 12px) in ${activeSvg.containerW}px container (viewBox width ${activeSvg.viewBoxW})`
          );
        }
      }
    }
    if (/<\/svg>/i.test(line)) activeSvg = null;

    // SVG presentation attributes
    for (const m of line.matchAll(/\b(fill|stroke|stop-color)\s*=\s*["']([^"']+)["']/gi)) {
      checkProperty(m[1], m[2], rel, lineNum, violations);
    }

    // Inline style="..."
    for (const m of line.matchAll(/\bstyle\s*=\s*["']([^"']+)["']/gi)) {
      for (const decl of m[1].split(";")) {
        const colon = decl.indexOf(":");
        if (colon === -1) continue;
        checkProperty(decl.slice(0, colon), decl.slice(colon + 1), rel, lineNum, violations);
      }
    }

    if (!isCss && /<style\b/i.test(line)) inStyleBlock = true;
    if (inStyleBlock && !inFontFace) {
      const cleanLine = line.replace(/\/\*.*?\*\//g, "");
      for (const decl of cleanLine.split(";")) {
        const match = decl.match(/^\s*([a-z-]+)\s*:\s*(.+?)\s*$/i);
        if (match && !match[1].startsWith("--")) {
          checkProperty(match[1], match[2], rel, lineNum, violations);
        }
      }
    }
    if (inFontFace && /\}/.test(line)) inFontFace = false;
    if (!isCss && /<\/style>/i.test(line)) inStyleBlock = false;
  });

  return violations;
}

function runFixtures() {
  const sloppyPath = path.join(__dirname, "fixtures", "sloppy.html");
  const cleanPath = path.join(__dirname, "fixtures", "clean.html");

  const sloppyViolations = checkFile(sloppyPath, __dirname);
  const cleanViolations = checkFile(cleanPath, __dirname);

  const expectedRules = [
    "no-pure-black",
    "no-gradient",
    "no-backdrop-filter",
    "no-emoji",
    "no-external-asset",
    "color-token",
    "font-family-token",
    "font-size-token",
    "spacing-token",
    "radius-token",
    "shadow-token",
    "svg-min-text",
  ];
  const foundRules = new Set(sloppyViolations.map((v) => v.rule));
  const missingRules = expectedRules.filter((r) => !foundRules.has(r));

  console.log(`Fixture sloppy.html: ${sloppyViolations.length} violations across ${foundRules.size} rules.`);
  for (const v of sloppyViolations) {
    console.log(`  ${v.file}:${v.line} [${v.rule}] ${v.detail}`);
  }
  console.log(`Fixture clean.html: ${cleanViolations.length} violations.`);
  for (const v of cleanViolations) {
    console.log(`  ${v.file}:${v.line} [${v.rule}] ${v.detail}`);
  }

  if (missingRules.length > 0 || cleanViolations.length > 0) {
    if (missingRules.length > 0) {
      console.error(`FAIL: sloppy.html missed expected rules: ${missingRules.join(", ")}`);
    }
    if (cleanViolations.length > 0) {
      console.error(`FAIL: clean.html had unexpected violations.`);
    }
    process.exit(1);
  }
  console.log("PASS: fixtures verified.");
}

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node check-tokens.mjs --fixtures | <path> [...]");
  process.exit(2);
}

if (args.includes("--fixtures")) {
  runFixtures();
} else {
  const files = collectFiles(args);
  let total = 0;
  for (const f of files) {
    const violations = checkFile(f, process.cwd());
    for (const v of violations) {
      console.log(`${v.file}:${v.line} [${v.rule}] ${v.detail}`);
    }
    total += violations.length;
  }
  console.log(`Checked ${files.length} file(s): ${total} violation(s).`);
  process.exit(total > 0 ? 1 : 0);
}
