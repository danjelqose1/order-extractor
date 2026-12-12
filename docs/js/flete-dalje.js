/* Standalone delivery documents. All mutations go only to /api/flete-dalje. */
(() => {
  'use strict';
  const root = document.getElementById('tabFleteDalje');
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const blankLine = () => ({ description: '', unit: 'm²', quantity: '', price: '' });
  let numberManual = false, lastSaved = null, archiveData = null, payments = [], records = [], current, baseline, loaded = false, busy = false;
  const snapshot = () => JSON.stringify(current);
  const dirty = () => current && snapshot() !== baseline;
  const canLeave = () => (!window.FleteDaljeClients || window.FleteDaljeClients.canLeave()) && (!dirty() || confirm('Ka ndryshime të paruajtura. Dëshironi t’i hidhni poshtë?'));
  // Keep the reference's Number parsing and Math.round per line, before summing.
  const number = value => {
    let text = String(value ?? '').trim().replace(/\s/g, '');
    if (text.includes(',') && !text.includes('.')) text = text.replace(',', '.');
    else if (text.includes(',') && text.includes('.')) text = text.replace(/\./g, '').replace(',', '.');
    return Number(text) || 0;
  };
  const lineValue = line => Math.round(number(line.quantity) * number(line.price));
  const money = value => new Intl.NumberFormat('sq-AL', { maximumFractionDigits: 0 }).format(value || 0);
  const total = doc => doc.lines.reduce((sum, line) => sum + lineValue(line), 0);
  const hasData = line => line.description.trim() || line.quantity.trim() || line.price.trim();
  const pad = doc => { while (doc.lines.length < 1) doc.lines.push(blankLine()); return doc; };
  const clientKey = name => String(name || '').normalize('NFKC').toLocaleLowerCase('sq').trim().replace(/\s+/g,' ');
  const nextNumber = (recipient='') => Math.max(0, ...records.filter(doc=>clientKey(doc.recipient)===clientKey(recipient)).map(doc=>doc.number)) + 1;
  const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`; };
  function fresh() {
    numberManual=false;
    current = { number: nextNumber(), recipient: '', date: today(), address: '', notes: '', lines: [blankLine()] };
    baseline = snapshot(); renderEditor(); renderArchive();
  }
  root.lang = 'sq';
  root.innerHTML = `
    <div class="fd-header">
      <div class="fd-view-tabs" role="group" aria-label="Pamja">
        <button class="btn primary" data-fd-view="editor" aria-pressed="true">Fletë-Dalje</button>
        <button class="btn" data-fd-view="clients" aria-pressed="false">Kartelat e klientëve</button>
      </div>
      <div class="fd-toolbar">
        <button class="btn" data-fd="history" aria-controls="fdArchive" aria-expanded="true">Historiku</button>
        <details id="fdTools">
          <summary class="btn">Backup & eksport</summary>
          <div class="fd-menu">
            <button class="btn" data-fd="csv">Eksporto Excel / CSV</button>
            <button class="btn" data-fd="backup">Eksporto backup</button>
            <button class="btn" data-fd="import">Importo backup</button>
            <p>Backup përfshin fletët, pagesat dhe gjendjet fillestare.</p>
          </div>
        </details>
        <input id="fdImport" type="file" accept="application/json,.json" hidden>
      </div>
    </div>
    <section id="fdClients" hidden aria-label="Kartelat e klientëve"></section>
    <p id="fdStatus" role="status" aria-live="polite"></p>
    <div class="fd-layout">
      <div class="fd-paper">
        <div class="fd-topbrand">
          <span id="fdSaveState" class="fd-pill" aria-live="polite"></span>
          <div class="fd-toolbar">
            <button class="btn" data-fd="new">+ Fletë e re</button>
            <button class="btn" data-fd="preview">Parapamje</button>
            <button class="btn" data-fd="print">Printo / PDF</button>
            <button class="btn primary" data-fd="save">Ruaj fletën</button>
          </div>
        </div>
        <div id="fdEditor">Duke ngarkuar fletët…</div>
      </div>
      <aside class="fd-archive" id="fdArchive">
        <div class="fd-archive-heading">
          <h3>Historiku i fletëve</h3>
          <button class="btn small" data-fd="refresh">Rifresko</button>
        </div>
        <input id="fdSearch" type="search" aria-label="Kërko në historik" placeholder="Nr., klienti, data ose adresa">
        <div id="fdCount"></div>
        <div id="fdRecords"></div>
      </aside>
    </div>
    <dialog id="fdPreview" aria-label="Parapamje e fletës">
      <div class="fd-toolbar">
        <strong>Parapamje · A5</strong>
        <button class="btn" data-fd="close-preview">Mbyll</button>
        <button class="btn primary" data-fd="print-preview">Printo / PDF</button>
      </div>
      <div class="fd-preview-scroll"></div>
    </dialog>`;
  const $ = id => root.querySelector(`#${id}`);
  const historyButton = root.querySelector('[data-fd="history"]');
  function showHistory(open) {
    $('fdArchive').hidden = !open;
    historyButton.setAttribute('aria-expanded', String(open));
    root.querySelector('.fd-layout').classList.toggle('fd-wide', !open);
  }
  showHistory(!matchMedia('(max-width: 760px)').matches);
  document.addEventListener('click', event => {
    if ($('fdTools').open && !event.target.closest('#fdTools summary')) $('fdTools').open = false;
  });
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape' && $('fdTools').open) {
      $('fdTools').open = false;
      $('fdTools').querySelector('summary').focus();
    }
  });
  function status(message, error=false) {
    $('fdStatus').textContent = message;
    $('fdStatus').classList.toggle('fd-error', error);
  }
  const labels = {description:'Emërtimi', unit:'Njësia', quantity:'Sasia', price:'Çmimi'};
  const valueOK = raw => {
    const text = String(raw).trim().replace(/\s/g,'');
    return !text || (/^[+-]?(?:(?:\d+(?:[.,]\d*)?|[.,]\d+)|\d{1,3}(?:\.\d{3})+,\d+)$/.test(text)
      && Math.abs(number(text)) <= 1e9);
  };
  function updateTotals() {
    let invalid = false;
    current.lines.forEach((line, i) => {
      const row = $('fdEditor').querySelector('tbody').rows[i];
      let valid = true;
      for (const key of ['quantity','price']) {
        const ok = valueOK(line[key]);
        row.querySelector(`[data-key="${key}"]`).setAttribute('aria-invalid', String(!ok));
        valid &&= ok;
      }
      invalid ||= !valid;
      row.querySelector('[data-amount]').textContent = !valid ? '!' : line.quantity.trim() && line.price.trim() ? money(lineValue(line)) : '—';
    });
    $('fdTotal').textContent = invalid ? '—' : money(total(current));
    $('fdSaveState').textContent = dirty() ? 'Pa ruajtur' : current.id ? 'E ruajtur' : 'Fletë e re';
    $('fdSaveState').classList.toggle('fd-dirty', !!dirty());
    const previous = !current.id && !dirty() && lastSaved;
    root.querySelector('[data-fd=print]').textContent = previous ? `Printo nr. ${previous.number}` : 'Printo / PDF';
    $('fdLineError').hidden = !invalid;
    status('');
  }
  function checkRows() {
    const first = $('fdEditor').querySelector('[aria-invalid=true]');
    if (!first) return true;
    first.focus();
    $('fdLineError').scrollIntoView({block:'nearest'});
    return false;
  }
  function lineHTML(line, i) {
    return `<tr><td>${i+1}</td>${Object.entries(labels).map(([key, label]) => `
      <td data-label="${label}"><input aria-label="${label} ${i+1}" data-line="${i}" data-key="${key}"
        value="${esc(line[key])}" type="text" maxlength="${key==='description'?1000:key==='unit'?40:100}"
        ${['quantity','price'].includes(key)?'inputmode="decimal"':key==='description'?'placeholder="p.sh. TR + 12 + TR"':''}></td>`).join('')}
      <td data-label="Vlera" data-amount="${i}"></td>
      <td><button class="btn small fd-remove" data-remove="${i}" aria-label="Hiq rreshtin ${i+1}" title="Hiq rreshtin">×</button></td></tr>`;
  }
  function renderEditor() {
    $('fdEditor').innerHTML = `
      <div class="fd-fields">
        <label class="fd-field-number">Nr. flete<input data-field="number" type="number" min="1" max="2147483646" step="1" value="${esc(current.number)}"></label>
        <label class="fd-field-recipient">Marrësi / Klienti<input data-field="recipient" type="text" maxlength="1000" placeholder="Emri i klientit" autocomplete="off" list="fdRecipientSuggestions" value="${esc(current.recipient)}"></label>
        <label class="fd-field-date">Data<input data-field="date" type="date" value="${esc(current.date)}"></label>
        <label class="fd-field-address">Adresa e dorëzimit<input data-field="address" type="text" maxlength="2000" placeholder="Adresa ose vendndodhja" value="${esc(current.address)}"></label>
      </div>
      <div class="fd-table-wrap">
        <table class="fd-items" aria-label="Artikujt">
          <thead><tr>${['Nr.','Emërtimi i mallit','Njësia','Sasia','Çmimi','Vlera',''].map(v=>`<th>${v}</th>`).join('')}</tr></thead>
          <tbody>${current.lines.map(lineHTML).join('')}</tbody>
        </table>
      </div>
      <p id="fdLineError" class="fd-error" role="alert" hidden>Kontrolloni sasinë ose çmimin e shënuar. Përdorni numra, p.sh. 3,75 ose 3.75.</p>
      <div class="fd-toolbar fd-row-tools">
        <button class="btn small" data-fd="add">+ Shto rresht</button>
        <button class="btn small tertiary" data-fd="reset" ${current.lines.length<2?'hidden':''}>Kthe në 1 rresht</button>
      </div>
      <div class="fd-footgrid">
        <label>Shënime (opsionale)<textarea data-field="notes" maxlength="5000" rows="2" placeholder="Transport, kërkesa të veçanta…">${esc(current.notes)}</textarea></label>
        <div class="fd-totals"><span>Totali në lekë</span><b id="fdTotal" aria-live="polite"></b></div>
      </div>`;
    const suggestions=document.createElement('datalist');
    suggestions.id='fdRecipientSuggestions';
    $('fdEditor').append(suggestions);
    updateSuggestions();
    updateTotals();
  }
  function updateSuggestions() {
    const suggestions = $('fdRecipientSuggestions');
    if (!suggestions) return;
    suggestions.innerHTML=(archiveData?.clients || []).filter(card=>card.key).map(card=>`<option value="${esc(card.name)}"></option>`).join('');

  }
  function renderArchive() {
    const query = $('fdSearch').value.trim().toLocaleLowerCase('sq');
    const matches = records.filter(doc => [doc.number, doc.recipient, doc.date, doc.address].some(v=>String(v).toLocaleLowerCase('sq').includes(query)));
    $('fdCount').textContent = query ? `${matches.length} nga ${records.length} fletë` : `${records.length} fletë ${records.length===1?'e ruajtur':'të ruajtura'}`;
    $('fdRecords').innerHTML = matches.length ? matches.map(doc=>`<article class="fd-entry ${current?.id===doc.id?'active':''}"><button class="fd-entry-open" data-open="${esc(doc.id)}"><span class="fd-entry-main"><strong>#${esc(doc.number)} · ${esc(doc.recipient)}</strong><span class="fd-amount">${money(total(doc))} lekë</span></span><span class="fd-meta">${esc(doc.date)} ${doc.address?'· '+esc(doc.address):''}</span></button><button class="btn small" data-print-document="${esc(doc.id)}">Printo / PDF</button> <button class="btn small danger" data-delete="${esc(doc.id)}" aria-label="Fshi fletën nr. ${esc(doc.number)}">Fshi</button></article>`).join('') : '<p class="fd-empty">Nuk ka fletë.</p>';
  }
  async function request(path = '', options = {}) {
    const response = await fetch(`${API_BASE}/api/flete-dalje${path}`, { ...options, headers: { 'Content-Type':'application/json', ...options.headers }, signal: AbortSignal.timeout(15000) });
    const body = await response.json();
    if (!response.ok) throw Error(typeof body.detail === 'string' ? body.detail : 'Të dhëna të pavlefshme. Kontrolloni fushat.');
    return body;
  }
  function receive(data) {
    archiveData = data;
    records = data.documents;
    payments = data.payments || [];
    loaded = true;
    if (lastSaved) lastSaved = records.find(doc => doc.id === lastSaved.id) || null;
    renderArchive();
    updateSuggestions();
    if (current && !current.id && !dirty()) updateTotals();
    window.FleteDaljeClients?.receive(data);
  }
  async function refresh() { receive(await request()); }
  async function load() {
    if (loaded || busy) return;
    busy = true;
    try { await refresh(); if (!current) fresh(); }
    catch(error) { showHistory(true); $('fdEditor').textContent='Arkivi nuk u ngarkua.'; status(`${error.message} Përdorni Rifresko për të provuar përsëri.`, true); }
    finally { busy=false; }
  }
  function download(name, data, type) {
    const url = URL.createObjectURL(new Blob([data], {type}));
    const a = document.createElement('a'); a.href=url; a.download=name; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  function print(doc=current, preview=false) {
    if (doc===current && !checkRows()) return;
    if (!preview && doc===current && dirty() && !confirm('Ka ndryshime të paruajtura. Printo pa i ruajtur?')) return;
    document.getElementById('fdPrint')?.remove();
    const sheet = document.createElement('div'); sheet.id='fdPrint'; sheet.lang='sq';
    sheet.innerHTML = `<h1>FLETË - DALJE</h1><div class="fd-print-fields">${[['number','Nr. flete'],['recipient','Marrësi / Klienti'],['date','Data'],['address','Adresa ku shkon malli']].map(([key,label])=>`<div class="fd-print-${key}"><span>${label}</span><p>${esc(doc[key])}</p></div>`).join('')}</div><table><thead><tr>${['Nr.','Emërtimi i mallit','Njësia','Sasia','Çmimi','Vlefta'].map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${doc.lines.map((line,i)=>`<tr><td>${i+1}</td><td>${esc(line.description)}</td><td>${esc(line.unit)}</td><td>${esc(line.quantity)}</td><td>${esc(line.price)}</td><td>${lineValue(line)?money(lineValue(line)):''}</td></tr>`).join('')}</tbody></table><div class="fd-print-total"><span><strong>SHUMA</strong><br>Totali në lekë</span><b>${money(total(doc))}</b></div><div class="fd-print-sign"><span>MARRËSI: ____________________________</span><span>Nënshkrimi: ______________________</span></div>${doc.notes?`<p class="fd-print-notes">Shënime: ${esc(doc.notes)}</p>`:''}`;
    if (preview) {
      sheet.removeAttribute('id');
      sheet.className = 'fd-preview-page';
      $('fdPreview').querySelector('.fd-preview-scroll').replaceChildren(sheet);
      $('fdPreview').showModal();
      return;
    }
    document.body.append(sheet); document.body.classList.add('fd-printing'); window.print();
  }
  window.addEventListener('afterprint',()=>{ document.body.classList.remove('fd-printing'); document.getElementById('fdPrint')?.remove(); });
  root.addEventListener('input',event=>{
    const el=event.target;
    if (el.closest('#fdClients')) return;
    if(el.id==='fdSearch') return renderArchive();
    if(el.dataset.field==='number') numberManual=true;
    if(el.dataset.field) current[el.dataset.field]=el.dataset.field==='number'?Number(el.value):el.value;
    if(el.dataset.field==='recipient' && !current.id && !numberManual) {
      current.number=nextNumber(current.recipient);root.querySelector('[data-field=number]').value=current.number;
    }
    if(el.dataset.line!==undefined) current.lines[Number(el.dataset.line)][el.dataset.key]=el.value;
    updateTotals();
  });
  function addRow() {
    if (current.lines.length >= 500) { status('Lejohen deri në 500 rreshta.', true); return; }
    current.lines.push(blankLine());
    $('fdEditor').querySelector('tbody').insertAdjacentHTML('beforeend', lineHTML(current.lines.at(-1), current.lines.length-1));
    root.querySelector('[data-fd=reset]').hidden = false;
    updateTotals();
    $('fdEditor').querySelector('tr:last-child [data-key=description]').focus();
  }
  root.addEventListener('keydown', event => {
    if (event.key !== 'Enter' || event.isComposing || busy || !event.target.matches('input[data-line]')) return;
    event.preventDefault();
    const cells = [...$('fdEditor').querySelectorAll('input[data-line]')];
    const next = cells[cells.indexOf(event.target) + (event.shiftKey ? -1 : 1)];
    if (next) { next.focus(); next.select(); }
    else if (!event.shiftKey && hasData(current.lines.at(-1))) addRow();
  });
  root.addEventListener('click', async event=>{
    const button=event.target.closest('button'); if(!button || busy || button.closest('#fdClients') || button.dataset.fdView) return;
    if (button.dataset.fd==='history') {
      showHistory($('fdArchive').hidden);
      if (!$('fdArchive').hidden) $('fdSearch').focus();
      return;
    }
    if (!current && !['new','refresh'].includes(button.dataset.fd)) return;
    if (button.dataset.fd==='add') { addRow(); return; }
    if (button.dataset.remove !== undefined) {
      const i = Number(button.dataset.remove);
      if (hasData(current.lines[i]) && !confirm(`Të hiqet rreshti ${i+1}?`)) return;
      current.lines.splice(i,1);
      pad(current);
      renderEditor();
      $('fdEditor').querySelector(`[data-line="${Math.min(i,current.lines.length-1)}"]`).focus();
      return;
    }
    busy=true;
    root.querySelector('.fd-view-tabs').inert=true;
    try {
      if(button.dataset.printDocument) {
        await refresh();const doc=records.find(row=>row.id===button.dataset.printDocument);
        if(!doc) throw Error('Fleta nuk u gjet.');print(doc);return;
      }
      if(button.dataset.open) {
        if(!canLeave()) return;
        $('fdEditor').inert=true;
        await refresh(); const doc=records.find(d=>d.id===button.dataset.open);
        if(!doc) throw Error('Fleta është fshirë.');
        window.FleteDaljeClients?.showEditor();
        current=pad(structuredClone(doc)); baseline=snapshot(); renderEditor(); renderArchive();
        if(matchMedia('(max-width: 760px)').matches) showHistory(false);
        root.querySelector('.fd-paper').scrollIntoView({block:'start'});
        return;
      }
      if(button.dataset.delete) {
        const doc=records.find(d=>d.id===button.dataset.delete);
        if(!confirm(`Të fshihet fleta nr. ${doc.number} për ${doc.recipient} (${money(total(doc))} lekë)?`)) return;
        if(current?.id===doc.id) {
          if (!canLeave()) return;
          $('fdEditor').inert=true;
        }
        await request(`/${encodeURIComponent(doc.id)}?version=${doc.version}`,{method:'DELETE'});
        await refresh(); if(current?.id===doc.id) fresh(); status('Fleta u fshi.'); return;
      }
      switch(button.dataset.fd) {
        case 'refresh': await refresh(); if(!current) fresh(); status('Historiku u rifreskua.'); break;
        case 'new': if(canLeave()) { $('fdEditor').inert=true; await refresh(); lastSaved=null; fresh(); } break;
        case 'reset': if(!current.lines.slice(1).some(hasData) || confirm('Rreshtat shtesë kanë të dhëna. T’i heq?')) { current.lines=current.lines.slice(0,1); renderEditor(); } break;
        case 'save': {
          if (!checkRows()) return;
          if(!Number.isInteger(current.number) || current.number<1 || current.number>2147483646 || !current.date) throw Error('Plotësoni numrin dhe datën.');
          const payload=structuredClone(current);
          payload.recipient=payload.recipient.trim(); payload.address=payload.address.trim(); payload.notes=payload.notes.trim();
          if(!payload.recipient) throw Error('Shkruaj emrin e marrësit / klientit.');
          payload.lines=payload.lines.filter(hasData);
          if(!payload.lines.length) throw Error('Shto të paktën një artikull.');
          if(payload.lines.some(line=>line.description.trim() && (!line.quantity.trim() || !line.price.trim())) && !confirm('Disa rreshta nuk kanë sasi ose çmim. Ta ruaj gjithsesi?')) return;
          if (current.id && clientKey(records.find(d=>d.id===current.id)?.recipient)!==clientKey(payload.recipient)
              && !confirm('Fleta do të kalojë te klienti tjetër. Pagesat mbeten në kartelën e mëparshme. Vazhdo?')) return;
          $('fdEditor').inert=true;
          const saved=await request(current.id?`/${encodeURIComponent(current.id)}`:'',{method:current.id?'PUT':'POST',body:JSON.stringify(payload)});
          lastSaved=structuredClone(saved);
          records=[saved,...records.filter(doc=>doc.id!==saved.id)];
          let refreshed=true;try {await refresh();} catch {refreshed=false;}
          fresh();
          status(`Fleta nr. ${saved.number} për ${saved.recipient} u ruajt. U hap një fletë e re.${refreshed?'':' Historiku nuk u rifreskua; provoni përsëri.'}`);break;
        }
        case 'close-preview': $('fdPreview').close(); break;
        case 'print-preview':
        case 'preview':
        case 'print': {
          if (button.dataset.fd==='print-preview') $('fdPreview').close();
          const doc = !current.id && !dirty() && lastSaved ? lastSaved : current;
          print(doc, button.dataset.fd==='preview');
          break;
        }
        case 'backup': await refresh(); download('flete-dalje-backup.json', JSON.stringify({format:'flete-dalje-v1',documents:records,payments,opening_balances:archiveData?.opening_balances || [],schema:1,exported:new Date().toISOString(),records:records.map(doc=>({num:doc.number,client:doc.recipient,date:doc.date,address:doc.address,notes:doc.notes,lines:doc.lines.filter(hasData).map(line=>({name:line.description,unit:line.unit,qty:line.quantity,price:line.price}))}))},null,2),'application/json'); break;
        case 'import': $('fdImport').click(); break;
        case 'csv': {
          await refresh();
          const safe = v => { let s=String(v??''); if(/^[\s]*[=+@-]/.test(s)) s="'"+s; return '"'+s.replace(/"/g,'""')+'"'; };
          const rows=[['Nr. flete','Data','Klienti','Adresa','Pozicioni','Emertimi','Njesia','Sasia','Cmimi','Vlefta','Shenime']];
          [...records].sort((a,b)=>a.number-b.number).forEach(doc=>doc.lines.filter(hasData).forEach((line,i)=>rows.push([doc.number,doc.date,doc.recipient,doc.address,i+1,line.description,line.unit,number(line.quantity),number(line.price),lineValue(line),doc.notes])));
          download('flete-dalje.csv','\uFEFF'+rows.map(row=>row.map(safe).join(';')).join('\r\n'),'text/csv;charset=utf-8'); break;
        }
      }
    } catch(error) { status(`Gabim: ${error.message}`, true); $('fdStatus').scrollIntoView({block:'nearest'}); }
    finally { busy=false; $('fdEditor').inert=false; root.querySelector('.fd-view-tabs').inert=false; }
  });
  $('fdImport').addEventListener('change',async event=>{
    const file=event.target.files[0]; if(!file || busy) return;
    busy=true; $('fdEditor').inert=true; root.querySelector('.fd-view-tabs').inert=true;
    try {
      if(file.size>20000000) throw Error('Backup është tepër i madh (maksimumi 20 MB).');
      const backup=JSON.parse(await file.text());
      if(!confirm('Të importohen fletët, pagesat dhe gjendjet fillestare? Regjistrimet ekzistuese nuk mbishkruhen; konfliktet e ndalojnë të gjithë importin.')) return;
      const data=await request('/import',{method:'POST',body:JSON.stringify(backup)}); receive(data); status('Backup u importua.');
    } catch(error) { status(`Importi dështoi: ${error.message}`,true); } finally { event.target.value=''; busy=false; $('fdEditor').inert=false; root.querySelector('.fd-view-tabs').inert=false; }
  });
  window.addEventListener('beforeunload',event=>{if(dirty()){event.preventDefault();event.returnValue='';}});
  window.FleteDalje={load,canLeave,refresh,request,getArchive:()=>archiveData};
  if (!root.hidden) load();
})();
