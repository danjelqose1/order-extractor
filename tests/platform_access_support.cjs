// Existing feature fixtures use a pre-authorized browser. End-to-end gate tests
// use the real FastAPI endpoint and never install this stub.
async function mockPlatformSession(page, origin = "http://127.0.0.1:5055") {
  await page.addInitScript(() => localStorage.setItem("loe.platform.session.v1", "A".repeat(43)));
  await page.route(origin + "/api/platform-access/session", route => route.fulfill({
    status: 204,
    headers: { "Access-Control-Allow-Origin": "*" },
  }));
}

module.exports = { mockPlatformSession };
