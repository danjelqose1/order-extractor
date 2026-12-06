(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const openButton = byId('platformOperatorOpen');
  const panel = byId('platformOperator');
  if (!openButton || !panel) return;

  const form = byId('platformOperatorForm');
  const unlock = byId('platformOperatorUnlock');
  const keyInput = byId('platformOperatorKey');
  const chat = byId('platformOperatorChat');
  const log = byId('platformOperatorLog');
  const review = byId('platformOperatorReview');
  const message = byId('platformOperatorMessage');
  const send = byId('platformOperatorSend');
  const status = byId('platformOperatorStatus');
  const history = [];
  const blocked = /perfect.?cut|\bbridge\b|password|passcode|access.?key|api.?key|auth.?token|credential|secret|endpoint|backend.?url/iu;
  const navigation = new Set(['extract', 'history', 'manual', 'processing', 'labels', 'telegram', 'pdfeditor',
    'scanstudio', 'fletedalje', 'invoices', 'analysis', 'settings', 'aidecisions']);
  const controlSelector = 'button, input, textarea, select, a[href], summary, [role="button"], [role="tab"]';
  let accessKey = '';
  let reviewAction = null;
  let busy = false;

  const tidy = (value, limit) => String(value ?? '').replace(/\s+/gu, ' ').trim().slice(0, limit);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const safeId = value => /^[1-9][0-9]{0,17}$/.test(String(value)) ? String(value) : null;

  function visible(node) {
    if (!node?.isConnected || node.closest('[hidden], [inert], [aria-hidden="true"]')) return false;
    return node.getClientRects().length > 0 && getComputedStyle(node).visibility === 'visible';
  }

  function modalRoot() {
    return [...document.querySelectorAll('dialog[open], .modal-layer:not([hidden]), [role="dialog"][aria-modal="true"], :popover-open')]
      .filter(node => !node.closest('[data-platform-operator]') && visible(node)).at(-1) || null;
  }

  function placePanel() {
    const nativeDialog = [...document.querySelectorAll('dialog[open], :popover-open')].filter(visible).at(-1);
    const parent = nativeDialog || document.body;
    if (panel.parentElement !== parent) parent.append(panel);
  }

  function setStatus(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function updateForm() {
    send.disabled = message.disabled = busy || !!reviewAction;
  }

  async function request(path, options = {}) {
    const response = await fetch(`${API_BASE}/api/operator${path}`, {
      ...options, cache: 'no-store', credentials: 'omit', redirect: 'error', signal: AbortSignal.timeout(95000),
      headers: { Authorization: `Bearer ${accessKey}`, ...options.headers },
    });
    if (response.ok) return response;
    const body = await response.json().catch(() => ({}));
    const error = new Error(typeof body.detail === 'string' ? body.detail : `Assistant request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }

  async function post(path, body) {
    return (await request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
  }

  function labelFor(node) {
    const aria = node.getAttribute('aria-labelledby')?.split(/\s+/u).map(id => byId(id)?.textContent || '').join(' ');
    const label = node.labels?.length ? [...node.labels].map(item => item.textContent).join(' ') : '';
    const cell = node.closest('td');
    const heading = cell && cell.closest('table')?.tHead?.rows[0]?.cells[cell.cellIndex]?.innerText;
    return tidy(node.getAttribute('aria-label') || aria || label || node.getAttribute('title') || node.placeholder ||
      node.innerText || (node.type === 'button' || node.type === 'submit' ? node.value : '') ||
      (node.matches('input,select,textarea') ? heading : '') || node.dataset.manualField || node.name || node.id, 180);
  }

  function controlContext(node) {
    const row = node.closest('tbody tr');
    if (!row) return tidy(node.closest('.card, dialog')?.querySelector('h2, h3, h4')?.innerText, 240);
    const fields = [...row.cells].slice(0, 4).map(cell => {
      const input = cell.querySelector('input:not([type="hidden"]):not([type="password"]):not([type="checkbox"])');
      if (input && blocked.test(`${input.id} ${input.name} ${labelFor(input)}`)) return '';
      return tidy(input ? input.value : cell.innerText, 52);
    }).filter(Boolean);
    return tidy([`Row ${row.sectionRowIndex + 1}`, ...fields].join(' · '), 240);
  }

  function describe(node, nav = false) {
    if (!node || node.disabled || node.readOnly || node.getAttribute('aria-disabled') === 'true' ||
        node.closest('[data-platform-operator], #tabPerfectCut, #bridgePicker, #bridgeManualPicker')) return null;
    if (nav ? (!node.isConnected || node.hidden || !navigation.has(node.dataset.tab)) : !visible(node)) return null;
    const label = labelFor(node);
    if (!label || blocked.test(`${node.id} ${node.name || ''} ${label}`)) return null;
    const context = nav ? '' : controlContext(node);
    if (nav) return { kind: 'navigate', label, context };
    if (node instanceof HTMLAnchorElement) {
      if (node.origin !== location.origin || node.pathname !== location.pathname || !node.hash || node.target === '_blank') return null;
      return { kind: 'click', label, context };
    }
    if (node instanceof HTMLButtonElement || node.matches('summary, [role="button"], [role="tab"]') ||
        (node instanceof HTMLInputElement && ['button', 'submit'].includes(node.type))) {
      return { kind: 'click', label, context };
    }
    if (node instanceof HTMLSelectElement && !node.multiple) {
      const options = [...node.options].filter(option => !option.disabled && !option.hidden && !option.parentElement.disabled)
        .slice(0, 50).map(option => ({ value: option.value.slice(0, 500), label: tidy(option.label, 160) }));
      return options.length ? { kind: 'select', label, context, value: node.value.slice(0, 500), options } : null;
    }
    if (node instanceof HTMLInputElement && ['checkbox', 'radio'].includes(node.type)) {
      return { kind: 'check', label, context, value: node.checked };
    }
    if (node instanceof HTMLTextAreaElement || (node instanceof HTMLInputElement &&
        ['text', 'search', 'number', 'date', 'time', 'datetime-local', 'month', 'week', 'email', 'tel', 'range', 'color'].includes(node.type))) {
      return { kind: 'fill', label, context, value: node.value.slice(0, 500) };
    }
    return null;
  }

  function pageText(root) {
    if (!root) return '';
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let text = '';
    while (walker.nextNode() && text.length < 6500) {
      const node = walker.currentNode;
      const content = tidy(node.textContent, 500);
      if (content && visible(node.parentElement) && !node.parentElement.closest(
        '[data-platform-operator], script, style, svg, option, textarea, #tabPerfectCut'
      )) text += `${content}\n`;
    }
    return text.slice(0, 6500);
  }

  function snapshot() {
    placePanel();
    const active = document.querySelector('main.app .tab-panel.active');
    const modal = modalRoot();
    const root = modal || active;
    const perfectCut = active?.id === 'tabPerfectCut';
    const title = tidy(byId('pageTitle')?.textContent || document.title, 160);
    byId('platformOperatorPage').textContent = title;
    const page = { id: crypto.randomUUID(), panel: active?.id || '', title, text: perfectCut ? '' : pageText(root), controls: [] };
    const manualId = active?.id === 'tabManualOrders' ? safeId(manualOrdersState.editingId) : null;
    const pdfId = active?.id === 'tabOrderDetail' ? safeId(appState.historyDetail.order?.id) : null;
    if (manualId) {
      page.order_id = `manual:${manualId}`;
      page.editing = !manualOrdersState.viewOnly;
    } else if (pdfId) {
      page.order_id = `pdf:${pdfId}`;
    }
    const targets = new Map();
    const cards = modal ? [] : [...document.querySelectorAll('#primaryNav button[data-tab]')].map(node => [node, true]);
    if (root && !perfectCut) cards.push(...[...root.querySelectorAll(controlSelector)].map(node => [node, false]));
    if (!active || perfectCut) return { page, targets, root };
    const encoder = new TextEncoder();
    let bytes = 12000;
    for (const [node, nav] of cards) {
      const control = describe(node, nav);
      if (!control) continue;
      bytes += encoder.encode(JSON.stringify(control)).length;
      if (bytes > 90000 || page.controls.length >= 250) break;
      const id = page.controls.length + 1;
      page.controls.push({ id, ...control });
      targets.set(id, { node, nav, control });
    }
    return { page, targets, root };
  }

  function applyPage(pending, context) {
    if (pending.page_id !== context.page.id || (!pending.automatic && context.root !== (modalRoot() || document.querySelector('main.app .tab-panel.active')))) {
      return { decision: 'stale', text: 'The screen changed before the action. No controls were operated.' };
    }
    const actions = pending.steps.map(step => ({ step, target: context.targets.get(step.control_id) }));
    function matches({ step, target }, compareContext = true) {
      const current = target && describe(target.node, target.nav);
      return current && current.kind === step.kind && current.label === step.label &&
        (!compareContext || current.context === target.control.context) && current.value === target.control.value &&
        JSON.stringify(current.options) === JSON.stringify(target.control.options) && (!pending.automatic || target.nav);
    }
    if (!actions.every(action => matches(action))) return { decision: 'stale', text: 'The controls changed before review. No controls were operated.' };
    let applied = 0;
    for (const action of actions) {
      if (!matches(action, false)) break;
      const { step, target: { node } } = action;
      if (step.kind === 'click' || step.kind === 'navigate') node.click();
      else if (step.kind === 'check') {
        if (node.type === 'radio' && step.value === false && node.checked) break;
        if (node.checked !== step.value) node.click();
      } else {
        const previous = node.value;
        node.value = step.value;
        if (node.value !== step.value) { node.value = previous; break; }
        node.dispatchEvent(new Event('input', { bubbles: true }));
        node.dispatchEvent(new Event('change', { bubbles: true }));
      }
      applied++;
    }
    return applied === actions.length ? { decision: 'observed', text: `Operated ${applied} control(s). Verify the new page state.` } :
      { decision: 'stale', text: `Operated ${applied} of ${actions.length} controls before the form changed. Inspect the page before continuing.` };
  }

  function addMessage(role, content) {
    const bubble = document.createElement('p');
    bubble.className = `platform-operator-bubble ${role}`;
    bubble.textContent = content;
    log.append(bubble);
    log.scrollTop = log.scrollHeight;
    history.push({ role, content });
  }

  function button(label, action, primary = false) {
    const control = document.createElement('button');
    control.type = 'button';
    control.className = `btn small${primary ? ' primary' : ''}`;
    control.textContent = label;
    control.addEventListener('click', action);
    return control;
  }

  const nameFor = label => String(label).replaceAll('_', ' ').replace(/^./u, c => c.toUpperCase());
  const artifacts = new Set();
  let reportedActions = 0;
  function showResults(result) {
    const entry = document.createElement('div');
    entry.className = 'platform-operator-result';
    for (const item of result.actions.slice(reportedActions)) {
      const row = document.createElement('p');
      row.textContent = item.target ? `${nameFor(item.name)} · ${item.target}` : nameFor(item.name);
      entry.append(row);
    }
    reportedActions = result.actions.length;
    for (const artifact of result.artifacts) {
      if (artifacts.has(artifact.artifact_id)) continue;
      artifacts.add(artifact.artifact_id);
      entry.append(button(`Download ${nameFor(artifact.kind)}`, async () => {
        try {
          const response = await request(`/artifacts/${encodeURIComponent(artifact.artifact_id)}`);
          const url = URL.createObjectURL(await response.blob());
          const link = document.createElement('a');
          link.href = url;
          link.download = `${artifact.kind}.${artifact.media_type === 'application/pdf' ? 'pdf' : 'json'}`;
          link.click();
          setTimeout(() => URL.revokeObjectURL(url), 10000);
        } catch (error) { setStatus(error.message); }
      }));
    }
    if (entry.childElementCount) log.append(entry);
    log.scrollTop = log.scrollHeight;
  }

  function showReview(result, context) {
    reviewAction = { result, context };
    const pending = result.pending;
    const title = document.createElement('h3');
    title.textContent = pending.kind === 'backend' ? nameFor(pending.title) : `Review actions in ${pending.title}`;
    const details = document.createElement(pending.kind === 'backend' ? 'dl' : 'ol');
    if (pending.kind === 'backend') {
      for (const [field, value] of Object.entries(pending.arguments)) {
        const label = document.createElement('dt');
        const line = document.createElement('dd');
        label.textContent = nameFor(field);
        line.textContent = typeof value === 'object' ? JSON.stringify(value, null, 2) : String(value);
        details.append(label, line);
      }
    } else if (pending.steps) {
      for (const step of pending.steps) {
        const line = document.createElement('li');
        line.textContent = `${nameFor(step.kind)} ${step.label}${step.context ? ` (${step.context})` : ''}${step.value != null ? ` → ${step.value}` : ''}`;
        details.append(line);
      }
    }
    const controls = document.createElement('div');
    controls.className = 'platform-operator-review-actions';
    controls.append(button('Apply', event => { if (event.isTrusted) decide(true); }, true),
      button('Decline', event => { if (event.isTrusted) decide(false); }));
    review.replaceChildren(title, details, controls);
    review.hidden = false;
    updateForm();
  }

  async function continueWith(result, context, approved) {
    const pending = result.pending;
    let decision = 'decline';
    let pageResult = '';
    if (approved) {
      if (pending.kind === 'backend') decision = 'apply';
      else if (pending.kind === 'observe') { decision = 'observed'; await wait(400); }
      else {
        const outcome = applyPage(pending, context);
        decision = outcome.decision;
        pageResult = outcome.text;
        await wait(280);
      }
    }
    const next = snapshot();
    return { result: await post(`/runs/${result.id}/continue`, { pending_id: pending.id, decision,
      page: next.page, page_result: pageResult }), context: next };
  }

  async function display(result, context) {
    for (;;) {
      showResults(result);
      if (result.message) addMessage('assistant', result.message);
      if (!result.pending) return;
      if (!result.pending.automatic || panel.hidden) {
        showReview(result, context);
        return;
      }
      ({ result, context } = await continueWith(result, context, true));
    }
  }

  async function working(action) {
    if (busy) return;
    busy = true;
    updateForm();
    setStatus('Working…');
    try { await action(); setStatus(''); }
    catch (error) { setStatus(error.message); }
    finally { busy = false; updateForm(); }
  }

  function decide(approved) {
    if (busy || !reviewAction) return;
    const { result, context } = reviewAction;
    review.hidden = true;
    reviewAction = null;
    void working(async () => {
      const next = await continueWith(result, context, approved);
      await display(next.result, next.context);
    });
  }

  openButton.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    openButton.setAttribute('aria-expanded', String(!panel.hidden));
    if (!panel.hidden) {
      snapshot();
      (accessKey ? message : keyInput).focus();
    }
  });
  byId('platformOperatorClose').addEventListener('click', () => {
    panel.hidden = true;
    openButton.setAttribute('aria-expanded', 'false');
    openButton.focus();
  });
  document.addEventListener('close', event => {
    if (!panel.hidden && event.target instanceof HTMLDialogElement) placePanel();
  }, true);
  document.addEventListener('toggle', event => {
    if (!panel.hidden && event.target.matches('[popover]')) placePanel();
  }, true);
  unlock.addEventListener('submit', event => {
    event.preventDefault();
    if (busy) return;
    accessKey = keyInput.value.trim();
    keyInput.value = '';
    void working(async () => {
      try { await request('/session'); }
      catch (error) { accessKey = ''; keyInput.focus(); throw error; }
      unlock.hidden = true;
      chat.hidden = false;
    }).then(() => { if (accessKey && !panel.hidden) message.focus(); });
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    const text = message.value.trim();
    if (!text || busy || reviewAction) return;
    const recent = history.slice(-12);
    addMessage('user', text);
    message.value = '';
    reportedActions = 0;
    void working(async () => {
      const context = snapshot();
      const result = await post('/runs', { message: text, history: recent, page: context.page,
        allow_routine_writes: byId('platformOperatorRoutine').checked });
      await display(result, context);
    });
  });
  message.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  fetch(`${API_BASE}/api/features`, { cache: 'no-store' }).then(response => response.ok ? response.json() : null)
    .then(features => { openButton.hidden = features?.platform_operator !== true; }).catch(() => {});
})();
