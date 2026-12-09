(() => {
  "use strict";

  const STORAGE_KEY = "loe.platform.session.v1";
  const SESSION_PATH = "/api/platform-access/session";
  const SESSION_HEADER = "X-Platform-Session";
  const RENDER_ORIGIN = "https://order-extractor-kdih.onrender.com";
  const LOCAL_ORIGIN = "http://127.0.0.1:5055";
  const onLoopback = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  const browserFetch = window.fetch.bind(window);
  const screen = document.getElementById("platformAccess");
  const form = document.getElementById("platformAccessForm");
  const field = document.getElementById("platformAccessCode");
  const toggle = document.getElementById("platformAccessToggle");
  const submit = document.getElementById("platformAccessSubmit");
  const retry = document.getElementById("platformAccessRetry");
  const error = document.getElementById("platformAccessError");
  const status = document.getElementById("platformAccessStatus");
  const statusText = document.getElementById("platformAccessStatusText");
  let token = null;
  let mounted = false;
  let busy = false;
  let reloading = false;

  function readStorage(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  }

  // Keep local mock servers working without accepting an arbitrary token destination.
  const apiOrigin = onLoopback
    ? (readStorage("loe.apiBase") === location.origin ? location.origin : LOCAL_ORIGIN)
    : RENDER_ORIGIN;

  function clearToken() {
    try { localStorage.removeItem(STORAGE_KEY); } catch { /* Storage disabled */ }
  }

  function removeLegacyDataCaches() {
    try {
      for (let index = localStorage.length - 1; index >= 0; index--) {
        const key = localStorage.key(index);
        if (key === "loe.analysis.snapshots.v2" || key?.startsWith("loe.history.cache.v1")) {
          localStorage.removeItem(key);
        }
      }
    } catch { /* Storage disabled */ }
  }

  function showCode(show) {
    field.type = show ? "text" : "password";
    toggle.textContent = show ? "Hide" : "Show";
    toggle.setAttribute("aria-label", show ? "Hide access code" : "Show access code");
  }

  function setBusy(value, message = "") {
    busy = value;
    status.hidden = !value;
    statusText.textContent = message;
    submit.disabled = value;
    retry.disabled = value;
    form.setAttribute("aria-busy", String(value));
  }

  function showScreen(show) {
    screen.hidden = !show;
    document.body.classList.toggle("platform-locked", show);
  }

  function resetPage() {
    if (reloading) return;
    reloading = true;
    showScreen(true);
    setBusy(true, "Checking access…");
    location.reload();
  }

  function expireToken() {
    if (readStorage(STORAGE_KEY) === token) clearToken();
    token = null;
    resetPage();
  }

  async function gateFetch(path, options = {}) {
    const controller = new AbortController();
    const deadline = setTimeout(() => controller.abort(), 65000);
    try {
      return await browserFetch(apiOrigin + path, {
        ...options,
        signal: controller.signal,
        credentials: "omit",
        cache: "no-store",
        redirect: "error",
      });
    } finally {
      clearTimeout(deadline);
    }
  }

  async function platformFetch(input, init) {
    const url = new URL(input instanceof Request ? input.url : input, location.href);
    if (url.origin !== apiOrigin || url.pathname === "/mcp" || url.pathname.startsWith("/mcp/")) {
      return browserFetch(input, init);
    }
    // Same-origin local static assets use the ordinary browser fetch.
    if (apiOrigin === location.origin && /\.(png|css|js)$/.test(url.pathname)) {
      return browserFetch(input, init);
    }
    const current = token;
    if (!current || readStorage(STORAGE_KEY) !== current) {
      resetPage();
      throw new Error("Platform access is required.");
    }
    const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
    headers.set(SESSION_HEADER, current);
    const response = await browserFetch(input, {
      ...init, headers, credentials: "omit", cache: "no-store", redirect: "error",
    });
    if (response.status === 401) {
      const body = await response.clone().json().catch(() => null);
      if (body?.detail === "PLATFORM_ACCESS_REQUIRED" && current === token) expireToken();
    }
    return response;
  }

  async function mountPlatform() {
    window.platformApiOrigin = apiOrigin;
    window.fetch = platformFetch;
    document.body.append(document.getElementById("platformContent").content.cloneNode(true));
    // The app uses classic scripts with shared globals. Load them in their
    // original order after their DOM has been inserted.
    for (const asset of document.getElementById("platformScripts").content.querySelectorAll("script[src]")) {
      await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = asset.src;
        script.onload = resolve;
        script.onerror = reject;
        document.body.append(script);
      });
    }
    mounted = true;
  }

  async function enterPlatform(value) {
    token = value;
    if (!mounted) {
      try {
        await mountPlatform();
      } catch {
        error.textContent = "The platform could not load. Reload the page to try again.";
        form.hidden = true;
        retry.textContent = "Reload page";
        retry.hidden = false;
        return;
      }
    }
    if (!reloading && readStorage(STORAGE_KEY) === value) showScreen(false);
    else resetPage();
  }

  async function verifySession({ foreground = false } = {}) {
    if (busy) return;
    const saved = readStorage(STORAGE_KEY);
    if (!saved) {
      if (mounted) return resetPage();
      retry.hidden = true;
      error.textContent = "";
      form.hidden = false;
      setBusy(false);
      return;
    }
    if (foreground && mounted && !screen.hidden) return;
    if (!foreground || !mounted) {
      form.hidden = true;
      retry.hidden = true;
      error.textContent = "";
    }
    setBusy(true, "Checking access…");
    try {
      const response = await gateFetch(SESSION_PATH, { headers: { [SESSION_HEADER]: saved } });
      if (response.status === 401) {
        if (saved === readStorage(STORAGE_KEY)) clearToken();
        if (mounted) return resetPage();
        form.hidden = false;
        error.textContent = "Your session ended. Enter the access code to continue.";
      } else if (response.status === 204 && saved === readStorage(STORAGE_KEY)) {
        await enterPlatform(saved);
      } else {
        throw new Error("Session check failed.");
      }
    } catch {
      if (!screen.hidden) {
        error.textContent = "The platform is temporarily unavailable. Please try again.";
        retry.hidden = false;
      }
    } finally {
      setBusy(false);
    }
  }

  toggle.addEventListener("click", () => showCode(field.type === "password"));
  retry.addEventListener("click", () => {
    if (retry.textContent === "Reload page") location.reload();
    else verifySession();
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (busy) return;
    setBusy(true, "Verifying access code…");
    error.textContent = "";
    field.removeAttribute("aria-invalid");
    const body = JSON.stringify({ code: field.value });
    field.value = "";
    showCode(false);
    try {
      const response = await gateFetch("/api/platform-access/unlock", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      });
      if (response.status === 401) {
        field.setAttribute("aria-invalid", "true");
        error.textContent = "Incorrect access code.";
        field.focus();
      } else if (response.status === 429) {
        const minutes = Math.max(1, Math.ceil((Number(response.headers.get("Retry-After")) || 900) / 60));
        error.textContent = `Too many attempts. Try again in ${minutes} minute${minutes === 1 ? "" : "s"}.`;
      } else if (response.ok) {
        const { token: issued } = await response.json();
        if (!/^[A-Za-z0-9_-]{43}$/.test(issued)) throw new Error("Invalid session.");
        try {
          localStorage.setItem(STORAGE_KEY, issued);
        } catch {
          error.textContent = "Allow website storage in this browser to unlock the platform.";
          return;
        }
        await enterPlatform(issued);
      } else {
        throw new Error("Unlock failed.");
      }
    } catch {
      error.textContent = "The platform is temporarily unavailable. Please try again.";
    } finally {
      setBusy(false);
    }
  });

  window.addEventListener("storage", event => {
    if (mounted && (event.key === STORAGE_KEY || event.key === null)) resetPage();
  });
  window.addEventListener("pagehide", event => {
    if (mounted && event.persisted) showScreen(true);
  });
  window.addEventListener("pageshow", event => {
    if (mounted && event.persisted) verifySession();
  });
  document.addEventListener("visibilitychange", () => {
    if (mounted && !document.hidden) verifySession({ foreground: true });
  });

  removeLegacyDataCaches();
  verifySession();
})();
