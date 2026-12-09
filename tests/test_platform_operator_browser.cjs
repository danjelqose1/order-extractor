const { mockPlatformSession } = require('./platform_access_support.cjs');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium, webkit } = require('playwright');

const root = path.resolve(__dirname, '../docs');
const base = 'http://127.0.0.1:5056';
const key = 'fixture-operator-key-12345678901234567890';
const order = { id: 7, client_name: 'Aureli', order_number: 'M-007', order_date: '2026-12-06', status: 'draft',
  manual_format: 'standard', row_count: 1, total_quantity: 2, total_area_m2: 1,
  rows: [{ id: 21, position: 'A', width_mm: 1000, height_mm: 500, quantity: 2, glass_type: '4F', final_area_m2: 1 }] };
const mediaTypes = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript' };

function control(page, label) {
  const found = page.controls.find(item => label.test(item.label));
  assert(found, `Missing ${label} in ${page.title}`);
  return found;
}

function action(page, steps, automatic = false) {
  return { id: 'fixture', actions: [], artifacts: [], pending: { id: 'pending', kind: 'page', title: page.title,
    automatic, page_id: page.id, steps: steps.map(([item, value]) => ({ control_id: item.id, kind: item.kind,
      label: item.label, context: item.context, value })) } };
}

(async () => {
  const browserType = process.env.OPERATOR_TEST_BROWSER === 'webkit' ? webkit : chromium;
  const browser = await browserType.launch({ headless: true, executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(() => localStorage.setItem('loe.apiBase', location.origin));
    let stage = 0, updated = null;
    await page.route('**/*', async route => {
      const req = route.request(), url = new URL(req.url());
      if (url.origin !== base) return route.fulfill({ body: '' });
      const json = data => route.fulfill({ json: data });
      if (url.pathname === '/api/features') return json({ platform_operator: true });
      if (url.pathname === '/manual-orders/7' && req.method() === 'PUT') {
        updated = req.postDataJSON();
        return json({ ...order, ...updated });
      }
      if (url.pathname === '/manual-orders/7') return json(updated ? { ...order, ...updated } : order);
      if (url.pathname === '/manual-orders') return json({ items: [order] });
      if (url.pathname === '/manual-orders/glass-types') return json({ items: ['4F'] });
      if (url.pathname === '/api/operator/session') {
        assert.equal(req.headers().authorization, `Bearer ${key}`);
        return json({ ready: true });
      }
      if (url.pathname === '/api/operator/runs') {
        const observation = req.postDataJSON().page;
        assert.equal(observation.panel, 'tabExtract');
        assert(!JSON.stringify(observation).includes(key));
        assert(!observation.controls.some(item => /perfect cut/i.test(item.label)));
        return json(action(observation, [[control(observation, /^Manual Orders$/), null]], true));
      }
      if (url.pathname === '/api/operator/runs/fixture/continue') {
        const body = req.postDataJSON(), observation = body.page;
        assert.equal(body.decision, 'observed');
        assert.equal(observation.panel, 'tabManualOrders');
        if (stage++ === 0) return json(action(observation, [[control(observation, /^Edit$/), null]]));
        if (stage === 2) {
          assert.equal(observation.order_id, 'manual:7');
          assert.equal(observation.editing, true);
          const height = control(observation, /^Height (mm|cm)/i);
          return json(action(observation, [[height, /Height cm/i.test(height.label) ? '68.5' : '685'],
            [control(observation, /^Save Changes$/), null]]));
        }
        assert.equal(updated.rows[0].height_mm, 685);
        return json({ id: 'fixture', actions: [], artifacts: [], message: 'Saved the height as 685 mm.' });
      }
      if (req.headers().accept?.includes('text/event-stream')) return route.fulfill({ status: 204, body: '' });
      if (/^\/(api|orders|manual-orders|events|analysis|telegram-files|healthz)(\/|$)/.test(url.pathname)) {
        return json({ items: [], files: [], rows: [], counts: {}, groups: {}, order_number: 'M-008' });
      }
      const name = url.pathname === '/' ? '/index.html' : url.pathname;
      const target = path.resolve(root, `.${name}`);
      if (!target.startsWith(root + path.sep) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
        return route.fulfill({ status: 404, body: '' });
      }
      return route.fulfill({ contentType: mediaTypes[path.extname(target)] || 'application/octet-stream', body: fs.readFileSync(target) });
    });
    await mockPlatformSession(page, base);
    await page.goto(base, { waitUntil: 'domcontentloaded' });
    await page.getByRole('button', { name: 'Assistant', exact: true }).click();
    await page.getByLabel('Assistant access key').fill(key);
    await page.getByRole('button', { name: 'Unlock' }).click();
    await page.getByRole('textbox', { name: 'Message the assistant' }).fill('Change the height on Aureli’s draft to 685 mm');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    const apply = page.locator('#platformOperatorReview').getByRole('button', { name: 'Apply' });
    await apply.click();
    await page.getByText('→ 685', { exact: false }).or(page.getByText('→ 68.5', { exact: false })).first().waitFor();
    assert.equal(updated, null, 'A proposed form edit must not save before approval');
    await apply.click();
    await page.getByText('Saved the height as 685 mm.').waitFor();
    assert.equal(updated.rows[0].height_mm, 685);
    assert.deepEqual(errors, []);
    console.log('Factory Assistant operated the real Manual Orders UI and saved the approved change in the fixture.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
