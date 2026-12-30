export function initTheme(storageKey = "alttez-r2-b-theme") {
  const params = new URLSearchParams(window.location.search);
  const queryTheme = params.get("theme");
  let saved = null;
  try {
    saved = localStorage.getItem(storageKey);
  } catch {}
  const prefersDark =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches;

  const initial =
    queryTheme === "light" || queryTheme === "dark"
      ? queryTheme
      : saved === "light" || saved === "dark"
        ? saved
        : prefersDark
          ? "dark"
          : "light";

  applyTheme(initial, storageKey, false);

  const btn = document.querySelector("[data-theme-toggle]");
  if (btn) {
    btn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const next = current === "dark" ? "light" : "dark";
      applyTheme(next, storageKey, true);
    });
  }
}

export function applyTheme(theme, storageKey, persist) {
  document.documentElement.setAttribute("data-theme", theme);
  if (persist) {
    try {
      localStorage.setItem(storageKey, theme);
    } catch {}
  }
  const btn = document.querySelector("[data-theme-toggle]");
  if (btn) {
    btn.setAttribute("aria-pressed", String(theme === "dark"));
    const label = btn.querySelector("[data-theme-label]");
    if (label) label.textContent = theme === "dark" ? "Broadsheet light" : "Observatory dark";
  }
}
