#!/usr/bin/env node
/**
 * Screenshot, DOM audit, interaction test, and throttled mobile performance harness
 * for ALTTEZ Predictive Explorer Round 2.
 * Usage: node explorer/design-r2/capture.mjs explorer/design-r2/a-broadcast
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn } from "node:child_process";

const CHROME_PATHS = [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
];

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".txt": "text/plain; charset=utf-8",
};

function findBrowser() {
  for (const p of CHROME_PATHS) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error("No headless Chromium/Edge binary found.");
}

function startStaticServer(rootDir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url, "http://127.0.0.1");
      let rel = decodeURIComponent(reqUrl.pathname);
      if (rel === "/") rel = "/index.html";
      const filePath = path.join(rootDir, rel);
      if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function launchBrowser(browserPath, userDataDir) {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      browserPath,
      [
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--remote-debugging-port=0",
        `--user-data-dir=${userDataDir}`,
        "about:blank",
      ],
      { stdio: ["ignore", "pipe", "pipe"] }
    );
    let stderr = "";
    const timer = setTimeout(() => {
      proc.kill();
      reject(new Error("Timed out waiting for DevTools WebSocket URL.\n" + stderr));
    }, 15000);

    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const match = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (match) {
        clearTimeout(timer);
        const wsUrl = new URL(match[1]);
        resolve({ proc, debugPort: Number(wsUrl.port) });
      }
    });
    proc.on("error", (err) => {
      clearTimeout(timer);
      reject(err);
    });
  });
}

async function connectTarget(debugPort) {
  const res = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
  const targets = await res.json();
  const page = targets.find((t) => t.type === "page") || targets[0];
  if (!page || !page.webSocketDebuggerUrl) {
    throw new Error("No debuggable page target found.");
  }
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });

  let nextId = 1;
  const pending = new Map();
  const listeners = new Map();

  ws.addEventListener("message", (event) => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (msg.method && listeners.has(msg.method)) {
      for (const fn of listeners.get(msg.method)) fn(msg.params);
    }
  });

  function send(method, params = {}) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }

  function on(method, fn) {
    if (!listeners.has(method)) listeners.set(method, []);
    listeners.get(method).push(fn);
  }

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Network.enable");
  await send("Emulation.setFocusEmulationEnabled", { enabled: true });

  return { ws, send, on };
}

async function navigateAndWait(cdp, url) {
  await cdp.send("Page.navigate", { url });
  await new Promise((r) => setTimeout(r, 900));
  await cdp.send("Runtime.evaluate", {
    expression: "document.fonts.ready",
    awaitPromise: true,
  });
  await new Promise((r) => setTimeout(r, 300));
}

async function settleScroll(cdp) {
  await cdp.send("Runtime.evaluate", {
    expression: `(async () => {
      const h = document.documentElement.scrollHeight;
      for (let y = 0; y <= h; y += 500) {
        window.scrollTo(0, y);
        await new Promise(r => setTimeout(r, 90));
      }
      window.scrollTo(0, 0);
      await new Promise(r => setTimeout(r, 250));
    })()`,
    awaitPromise: true,
  });
}

async function captureShot(cdp, outPath, width, height, mobile = false) {
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile,
  });
  await new Promise((r) => setTimeout(r, 250));
  await settleScroll(cdp);
  const { result } = await cdp.send("Runtime.evaluate", {
    expression: "Math.min(Math.max(document.documentElement.scrollHeight, 900), 4600)",
    returnByValue: true,
  });
  const clipHeight = Number(result.value) || height;
  const shot = await cdp.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: true,
    clip: { x: 0, y: 0, width, height: clipHeight, scale: 1 },
  });
  fs.writeFileSync(outPath, Buffer.from(shot.data, "base64"));
}

async function auditViewport(cdp, width, height, mobile = false) {
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile,
  });
  await new Promise((r) => setTimeout(r, 200));
  const { result } = await cdp.send("Runtime.evaluate", {
    expression: `(() => {
      const overflow = document.documentElement.scrollWidth > window.innerWidth;
      const smallText = [];
      const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
      let node;
      while ((node = walk.nextNode())) {
        const style = getComputedStyle(node);
        if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) === 0) continue;
        const rect = node.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;
        const hasDirectText = [...node.childNodes].some(c => c.nodeType === 3 && c.textContent.trim().length > 0);
        if (hasDirectText) {
          const fs = parseFloat(style.fontSize);
          if (fs > 0 && fs < 11.9) {
            smallText.push({ tag: node.tagName, fs, text: node.textContent.trim().slice(0, 30) });
          }
        }
      }
      const smallTargets = [];
      for (const el of document.querySelectorAll("button, nav a, select, input, [role=button], [tabindex='0']")) {
        const style = getComputedStyle(el);
        if (style.display === "none" || style.visibility === "hidden") continue;
        const r = el.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        if (r.height < 43.5 || r.width < 43.5) {
          smallTargets.push({ tag: el.tagName, w: Math.round(r.width), h: Math.round(r.height), text: (el.innerText || el.getAttribute("aria-label") || "").trim().slice(0, 30) });
        }
      }
      return { overflow, scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth, smallText: smallText.slice(0, 8), smallTargets: smallTargets.slice(0, 8) };
    })()`,
    returnByValue: true,
  });
  return result.value;
}

async function runInteractionTests(cdp, pageType) {
  const { result } = await cdp.send("Runtime.evaluate", {
    expression: `(() => {
      const report = { themeToggled: false, tableToggled: false, dataOrKeyOk: false };
      const html = document.documentElement;
      const beforeTheme = html.getAttribute("data-theme");
      const themeBtn = document.querySelector("[data-theme-toggle]");
      if (themeBtn) {
        themeBtn.click();
        const afterTheme = html.getAttribute("data-theme");
        report.themeToggled = beforeTheme !== afterTheme && localStorage.length > 0;
        themeBtn.click();
      }
      const tableBtn = document.querySelector("[data-table-toggle]");
      if (tableBtn) {
        tableBtn.click();
        const visTable = [...document.querySelectorAll("table")].some(t => t.offsetParent !== null);
        report.tableToggled = visTable;
        tableBtn.click();
      }
      if ("${pageType}" === "overview") {
        const h1Before = document.querySelector("[data-verdict-headline]")?.textContent || "";
        const tabs = [...document.querySelectorAll("[data-view-btn]")];
        if (tabs.length > 1) {
          tabs[1].click();
          const h1After = document.querySelector("[data-verdict-headline]")?.textContent || "";
          report.dataOrKeyOk = h1Before !== h1After && h1After.length > 15;
          tabs[0].click();
        }
      } else {
        const inspBefore = document.querySelector("#game-inspector")?.textContent || "";
        const focusTarget = document.querySelector("[data-sequence-item]") || document.querySelector("[data-sequence-chart]");
        if (focusTarget) {
          focusTarget.focus();
          focusTarget.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
          const inspAfter = document.querySelector("#game-inspector")?.textContent || "";
          report.dataOrKeyOk = inspAfter.length > 10 && inspAfter !== inspBefore;
        }
      }
      return report;
    })()`,
    returnByValue: true,
  });
  return result.value;
}

async function measureThrottledMobilePerf(cdp, url) {
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 390,
    height: 844,
    deviceScaleFactor: 2,
    mobile: true,
  });
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: 150,
    downloadThroughput: 204800,
    uploadThroughput: 96000,
  });
  await cdp.send("Page.navigate", { url });
  await new Promise((r) => setTimeout(r, 2400));
  const { result } = await cdp.send("Runtime.evaluate", {
    expression: `new Promise((resolve) => {
      let lcp = 0;
      const po = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) lcp = entry.startTime;
      });
      try { po.observe({ type: "largest-contentful-paint", buffered: true }); } catch {}
      setTimeout(() => {
        const paints = performance.getEntriesByType("paint");
        const fcpEntry = paints.find(p => p.name === "first-contentful-paint");
        const nav = performance.getEntriesByType("navigation")[0];
        resolve({
          fcpMs: fcpEntry ? Math.round(fcpEntry.startTime) : null,
          lcpMs: lcp ? Math.round(lcp) : (fcpEntry ? Math.round(fcpEntry.startTime) : null),
          domContentLoadedMs: nav ? Math.round(nav.domContentLoadedEventEnd) : null,
        });
      }, 250);
    })`,
    awaitPromise: true,
    returnByValue: true,
  });
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 1 });
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: 0,
    downloadThroughput: -1,
    uploadThroughput: -1,
  });
  return result.value;
}

async function main() {
  const dirArg = process.argv[2];
  if (!dirArg) {
    console.error("Usage: node explorer/design-r2/capture.mjs <direction-dir>");
    process.exit(1);
  }
  const dirAbs = path.resolve(dirArg);
  const distDir = path.join(dirAbs, "dist");
  if (!fs.existsSync(distDir)) {
    throw new Error(`dist/ not found at ${distDir}. Run npm run build first.`);
  }
  const shotsDir = path.join(dirAbs, "shots");
  fs.mkdirSync(shotsDir, { recursive: true });

  const browserPath = findBrowser();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "alttez-r2-"));
  const { server, port } = await startStaticServer(distDir);
  let proc;

  const consoleErrors = [];
  const externalRequests = [];
  const failedLocal = [];

  try {
    const launched = await launchBrowser(browserPath, userDataDir);
    proc = launched.proc;
    const cdp = await connectTarget(launched.debugPort);

    cdp.on("Runtime.consoleAPICalled", (p) => {
      if (p.type === "error") consoleErrors.push(JSON.stringify(p.args));
    });
    cdp.on("Runtime.exceptionThrown", (p) => {
      consoleErrors.push(p.exceptionDetails?.text || "Runtime exception");
    });
    cdp.on("Network.requestWillBeSent", (p) => {
      const u = p.request?.url || "";
      if (u.startsWith("http://") || u.startsWith("https://")) {
        if (!u.startsWith(`http://127.0.0.1:${port}`)) externalRequests.push(u);
      }
    });
    cdp.on("Network.responseReceived", (p) => {
      if (p.response?.status >= 400 && p.response?.url?.startsWith(`http://127.0.0.1:${port}`)) {
        failedLocal.push(`${p.response.status} ${p.response.url}`);
      }
    });

    const pages = [
      { key: "overview", file: "index.html" },
      { key: "streaks", file: "streaks.html" },
    ];

    const metrics = { direction: path.basename(dirAbs), pages: {}, consoleErrors, externalRequests, failedLocal };

    for (const pg of pages) {
      const base = `http://127.0.0.1:${port}/${pg.file}`;
      await navigateAndWait(cdp, `${base}?theme=light`);
      await captureShot(cdp, path.join(shotsDir, `${pg.key}-1440-light.png`), 1440, 900, false);

      const audit1440 = await auditViewport(cdp, 1440, 900, false);
      const audit390 = await auditViewport(cdp, 390, 844, true);
      const audit320 = await auditViewport(cdp, 320, 700, true);
      await runInteractionTests(cdp, pg.key);
      await cdp.send("Runtime.evaluate", { expression: "document.activeElement?.blur?.()" });
      const interactions = await runInteractionTests(cdp, pg.key);
      await cdp.send("Runtime.evaluate", { expression: "document.activeElement?.blur?.()" });

      await captureShot(cdp, path.join(shotsDir, `${pg.key}-390-light.png`), 390, 844, true);

      await navigateAndWait(cdp, `${base}?theme=dark`);
      await captureShot(cdp, path.join(shotsDir, `${pg.key}-1440-dark.png`), 1440, 900, false);

      const perf = await measureThrottledMobilePerf(cdp, `${base}?theme=light`);

      metrics.pages[pg.key] = { audit1440, audit390, audit320, interactions, perf };
    }

    fs.writeFileSync(path.join(shotsDir, "metrics.json"), JSON.stringify(metrics, null, 2) + "\n", "utf8");
    console.log(JSON.stringify(metrics, null, 2));

    const hasFailure =
      consoleErrors.length > 0 ||
      externalRequests.length > 0 ||
      failedLocal.length > 0 ||
      Object.values(metrics.pages).some(
        (p) =>
          p.audit1440.overflow ||
          p.audit390.overflow ||
          p.audit320.overflow ||
          p.audit1440.smallText.length > 0 ||
          p.audit390.smallText.length > 0 ||
          p.audit1440.smallTargets.length > 0 ||
          p.audit390.smallTargets.length > 0 ||
          !p.interactions.themeToggled ||
          !p.interactions.tableToggled ||
          !p.interactions.dataOrKeyOk ||
          (p.perf.fcpMs && p.perf.fcpMs >= 2500) ||
          (p.perf.lcpMs && p.perf.lcpMs >= 2500)
      );

    if (hasFailure) {
      console.error("Audit checks reported one or more issues.");
      process.exitCode = 1;
    }
  } finally {
    if (proc) proc.kill();
    server.close();
    await new Promise((r) => setTimeout(r, 250));
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
