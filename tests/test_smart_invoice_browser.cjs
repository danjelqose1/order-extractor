// Run against a disposable local server seeded by smart_invoice_qa_server.py.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 1280, height: 840 } });
  page.setDefaultTimeout(7000);
  page.on("pageerror", (e) => console.error(e.message));
  try {
    // The feature should not require native dialog, modern PDF.js or pointer capture.
    await page.addInitScript(() => {
      window.HTMLDialogElement = undefined;
      window.pdfjsLib = undefined;
      Element.prototype.setPointerCapture = undefined;
    });
    await page.route("https://**/*", (route) => route.abort());
    await page.goto("http://127.0.0.1:5500/");
    await page.fill("#platformAccessCode", process.env.PLATFORM_TEST_CODE);
    await page.press("#platformAccessCode", "Enter");
    await page.click('[data-tab="history"]');
    await page.click(".history-row-actions summary");
    await page.click('[data-action="smart-invoice"]');
    await page.fill("#si-rate0", "5800");
    await page.check("#si-check");
    await page.waitForSelector("#si-marks span");
    await page.getByText("Total 41470 ALL", { exact: true }).waitFor();
    const mark = await page.locator("#si-marks span").boundingBox();
    await page.mouse.move(mark.x + 5, mark.y + 5);
    await page.mouse.down();
    await page.mouse.move(mark.x + 7, mark.y + 12);
    await page.mouse.up();
    await page.click("#si-main");
    await page.waitForSelector("#si-back:visible");
    await page.waitForSelector("#si-paper:visible");
    await page.screenshot({ path: "/tmp/smart-preview.png" });
    await page.click("#si-main");
    const download = page.waitForEvent("download");
    await page.click("#si-history button:first-of-type");
    assert.match((await download).suggestedFilename(), /priced-.*pdf/);
    const popup = page.waitForEvent("popup");
    await page.click("#si-history button:last-of-type");
    const viewer = await popup;
    await viewer.waitForURL("blob:**", { waitUntil: "commit" });
    await viewer.close();
    await page.click("#si-close");
    await page.waitForSelector(".smart-badge");
  } catch (e) {
    await page.screenshot({ path: "/tmp/smart-error.png" });
    throw e;
  } finally {
    await browser.close();
  }
})();
