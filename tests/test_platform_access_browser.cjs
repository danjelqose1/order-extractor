// Run against a local Render-equivalent backend on :5055 with a disposable data directory.
const assert = require("node:assert/strict");
const { mkdtemp, rm } = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { chromium, devices, webkit } = require("playwright");

const frontend = process.env.PLATFORM_TEST_FRONTEND || "http://127.0.0.1:5500";
const code = process.env.PLATFORM_TEST_CODE;
const engine = process.env.PLATFORM_TEST_WEBKIT ? webkit : chromium;
const storageKey = "loe.platform.session.v1";
if (!code) throw new Error("Set PLATFORM_TEST_CODE to the disposable backend fixture code.");

const launch = engine === webkit
  ? devices["iPhone 13"]
  : { executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium", args: ["--no-sandbox"] };

async function waitFor(page, selector, state = "visible") {
  return page.locator(selector).first().waitFor({ state });
}

async function locked(page) {
  await waitFor(page, "#platformAccessForm");
  assert.equal(await page.locator(".app-sidebar").count(), 0);
  assert.equal(await page.locator('script[src*="/app.js"]').count(), 0);
}

(async () => {
  const profile = await mkdtemp(path.join(os.tmpdir(), "order-extractor-browser-"));
  let context;
  try {
    context = await engine.launchPersistentContext(profile, launch);
    let page = context.pages()[0];
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const protectedCalls = [];
    page.on("request", request => {
      if (request.url().includes(":5055/") && !request.url().includes("/api/platform-access/")) {
        protectedCalls.push(request.url());
      }
    });

    await page.goto(frontend + "/?year=2025#history");
    await locked(page);
    assert.deepEqual(protectedCalls, []);
    assert.equal(await page.locator("#platformAccessTitle").textContent(), "Order Extractor");
    const initialViewport = page.viewportSize();
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (initialViewport) await page.setViewportSize(initialViewport);
    if (process.env.PLATFORM_TEST_SCREENSHOT) {
      await page.screenshot({ path: process.env.PLATFORM_TEST_SCREENSHOT });
    }
    const field = page.getByLabel("Access code", { exact: true });
    await field.fill("wrong");
    await page.getByRole("button", { name: "Show access code" }).click();
    assert.equal(await field.getAttribute("type"), "text");
    await page.getByRole("button", { name: "Hide access code" }).click();
    assert.equal(await field.getAttribute("type"), "password");
    await field.press("Enter");
    await page.getByText("Incorrect access code.").waitFor();
    assert.equal(await field.inputValue(), "");

    await field.fill(code);
    await field.press("Enter");
    await waitFor(page, "#platformAccess", "hidden");
    await waitFor(page, ".app-sidebar");
    const saved = await page.evaluate(key => localStorage.getItem(key), storageKey);
    assert.match(saved, /^[A-Za-z0-9_-]{43}$/);
    assert.notEqual(saved, code);
    assert.deepEqual(await context.cookies(), []);

    const mobileNav = page.locator("#mobileNavToggle");
    if (await mobileNav.isVisible()) await mobileNav.click();
    await page.locator('[data-tab="manual"]').click();
    await waitFor(page, "#tabManualOrders");
    if (await mobileNav.isVisible()) await mobileNav.click();
    await page.locator('[data-tab="history"]').click();
    await waitFor(page, "#tabHistory");

    const documentCors = { "Access-Control-Allow-Origin": new URL(frontend).origin };
    const fixtureFile = {
      id: 123,
      original_filename: "fixture.png",
      view_url: "/telegram-files/123/view",
      download_url: "/telegram-files/123/download",
      mime_type: "image/png",
    };
    await page.route("http://127.0.0.1:5055/telegram-files?*", route => route.fulfill({
      json: { items: [fixtureFile] }, headers: documentCors,
    }));
    const documentTokens = [];
    await page.route("http://127.0.0.1:5055/telegram-files/123/{view,download}", async route => {
      documentTokens.push(await route.request().headerValue("x-platform-session"));
      await route.fulfill({
        path: path.join(__dirname, "../docs/ce.png"), contentType: "image/png", headers: documentCors,
      });
    });
    if (await mobileNav.isVisible()) await mobileNav.click();
    await page.locator('[data-tab="telegram"]').click();
    await waitFor(page, "#telegramLiveStatus.connected");
    await page.getByRole("button", { name: "View PDF", exact: true }).click();
    await page.waitForSelector('#telegramPdfFrame[src^="blob:"]');
    const download = page.waitForEvent("download");
    await page.locator("#telegramPdfDownload").click();
    assert.equal((await download).suggestedFilename(), "fixture.png");
    assert.deepEqual(documentTokens, [saved, saved]);
    await page.locator("#telegramPdfClose").click();
    await page.reload({ waitUntil: "domcontentloaded" });
    await waitFor(page, "#platformAccess", "hidden");
    assert.deepEqual(errors, []);

    await context.close();
    context = await engine.launchPersistentContext(profile, launch);
    page = context.pages()[0];
    let releaseSession;
    const hold = new Promise(resolve => { releaseSession = resolve; });
    await page.route("**/api/platform-access/session", async route => {
      await hold;
      await route.continue();
    });
    await page.goto(frontend, { waitUntil: "domcontentloaded" });
    await page.getByText("Checking access…").waitFor();
    assert.equal(await page.locator(".app-sidebar").count(), 0);
    releaseSession();
    await waitFor(page, "#platformAccess", "hidden");
    await page.unroute("**/api/platform-access/session");

    await page.route("**/api/platform-access/session", route => route.abort());
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.getByText("The platform is temporarily unavailable. Please try again.").waitFor();
    assert.equal(await page.locator(".app-sidebar").count(), 0);
    assert.equal(await page.evaluate(key => localStorage.getItem(key), storageKey), saved);
    await page.unroute("**/api/platform-access/session");
    await page.getByRole("button", { name: "Try again" }).click();
    await waitFor(page, "#platformAccess", "hidden");

    await page.addInitScript(key => {
      if (sessionStorage.getItem("replace-fixture-token")) {
        sessionStorage.removeItem("replace-fixture-token");
        localStorage.setItem(key, "A".repeat(43));
      }
    }, storageKey);
    await page.evaluate(() => sessionStorage.setItem("replace-fixture-token", "1"));
    await page.reload();
    await locked(page);
    await page.getByText("Your session ended. Enter the access code to continue.").waitFor();
    assert.equal(await page.evaluate(key => localStorage.getItem(key), storageKey), null);

    // A fresh browser context has no token even though the old one can still be valid.
    await context.close();
    context = await engine.launchPersistentContext("", launch);
    page = context.pages()[0];
    await page.goto(frontend + "/?year=2025#invoices");
    await locked(page);
    await page.getByLabel("Access code", { exact: true }).fill(code);
    await page.getByRole("button", { name: "Unlock Platform" }).click();
    await waitFor(page, "#platformAccess", "hidden");
    await page.evaluate(() => localStorage.clear());
    await page.reload();
    await locked(page);
    console.log(`${engine.name()}: first visit, Enter, masking, responsive layout, refresh, browser restart, new browser, outage retry, tampering, storage clearing and protected document transfers passed.`);
  } finally {
    await context?.close();
    await rm(profile, { recursive: true, force: true });
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
