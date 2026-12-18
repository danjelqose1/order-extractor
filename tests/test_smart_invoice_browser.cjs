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
    const files = [
      { id: 91, original_filename: "Example.pdf", linked_order_id: 1 },
      { id: 92, original_filename: "Unlinked.pdf" },
    ];
    await page.route("**/telegram-files?*", (route) => route.fulfill({ json: { items: files } }));
    await page.route("**/telegram-files/91/mark-pdf-printed", (route) =>
      route.fulfill({ json: { file: files[0] } }),
    );
    // Exercise the real popup and PDF load, intercepting print before it reaches a printer.
    await page.addInitScript(() => {
      const open = window.open.bind(window);
      window.open = (...args) => {
        const popup = open(...args);
        if (!popup) return popup;
        const create = popup.document.createElement.bind(popup.document);
        popup.document.createElement = (tag) => {
          const el = create(tag);
          if (tag === "iframe")
            el.addEventListener("load", () => {
              el.contentWindow.print = () => (el.dataset.printed = "yes");
            });
          return el;
        };
        return popup;
      };
    });
    async function enhanced() {
      await page.click('[data-tab="telegram"]');
      const button = page.locator('[data-telegram-action="print"] + [data-telegram-action="print-enhanced"]');
      assert.ok(await button.last().isDisabled());
      const popup = page.waitForEvent("popup");
      const file = page.waitForResponse((r) => r.url().includes("/orders/1/smart-pdf/file/"));
      const marked = page.waitForRequest("**/telegram-files/91/mark-pdf-printed");
      await button.first().click();
      const viewer = await popup;
      await viewer.waitForSelector('iframe[data-printed="yes"][src^="blob:"]');
      await marked;
      assert.equal((await file).headers()["content-type"], "application/pdf");
      assert.equal(await page.locator(".smart-layer").count(), 0);
      await viewer.close();
      return (await file).url();
    }
    await page.goto("http://127.0.0.1:5500/");
    await page.fill("#platformAccessCode", process.env.PLATFORM_TEST_CODE);
    await page.press("#platformAccessCode", "Enter");
    const original = await enhanced();
    await page.click('[data-tab="history"]');
    await page.click(".history-row-actions summary");
    await page.click('[data-action="smart-invoice"]');
    await page.getByText("Ready to print", { exact: true }).waitFor();
    await page.waitForSelector("#si-paper:visible");
    await page.getByText("Total 41470 ALL", { exact: true }).waitFor();
    await page.screenshot({ path: "/tmp/smart-automatic.png" });
    const directPrint = page.waitForEvent("popup");
    await page.click("#si-print");
    const pdf = await directPrint;
    await pdf.waitForURL("blob:**", { waitUntil: "commit" });
    await pdf.close();
    await page.waitForSelector("#si-history button");
    await page.click("#si-close");
    await page.click(".history-row-actions summary");
    await page.click('[data-action="smart-invoice"]');
    await page.click("#si-back");
    await page.waitForSelector("#si-marks span");
    assert.equal(await page.isChecked("#si-remember0"), false);
    await page.fill("#si-rate0", "6000");
    await page.getByText("Total 42900 ALL", { exact: true }).waitFor();
    const mark = await page.locator("#si-marks span").boundingBox();
    await page.mouse.move(mark.x + 5, mark.y + 5);
    await page.mouse.down();
    await page.mouse.move(mark.x + 7, mark.y + 12);
    await page.mouse.up();
    await page.click("#si-main");
    await page.waitForSelector("#si-back:visible");
    await page.waitForSelector("#si-paper:visible");
    await page.screenshot({ path: "/tmp/smart-preview.png" });
    const download = page.waitForEvent("download");
    await page.click("#si-download");
    await page
      .locator("#si-history")
      .getByText(/42900 ALL/)
      .first()
      .waitFor();
    assert.match((await download).suggestedFilename(), /priced-.*pdf/);
    const popup = page.waitForEvent("popup");
    await page.locator("#si-history button:last-of-type").first().click();
    const viewer = await popup;
    await viewer.waitForURL("blob:**", { waitUntil: "commit" });
    await viewer.close();
    await page.click("#si-close");
    await page.waitForSelector(".smart-badge");
    const revised = await enhanced();
    assert.notEqual(revised, original);
    assert.equal(await enhanced(), revised);
    await page.screenshot({ path: "/tmp/smart-documents.png" });
    // Simulate a new order that needs a rate. Keep the real editor and history calls.
    await page.route("**/smart-pdf/generate?prefer_saved=true", async (route) => {
      const response = await route.fetch({
        url: route.request().url().split("/generate")[0],
        method: "GET",
        postData: "",
      });
      const info = await response.json();
      info.groups[0].rates = {};
      info.groups[0].remember_new = true;
      info.missing = ["Enter the missing rate."];
      await route.fulfill({ json: info });
    });
    const pending = page.waitForEvent("popup");
    await page.locator('[data-telegram-action="print-enhanced"]').first().click();
    await page.waitForSelector("#si-rate0");
    assert.equal(await page.inputValue("#si-rate0"), "");
    assert.ok(await page.isChecked("#si-remember0"));
    assert.equal(await page.inputValue("#si-scope0"), "customer");
    assert.ok((await pending).isClosed());
  } catch (e) {
    await page.screenshot({ path: "/tmp/smart-error.png" });
    throw e;
  } finally {
    await browser.close();
  }
})();
