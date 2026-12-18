// Classic script, server-rendered PDF pages and ordinary mouse events for factory PCs.
function smartInvoiceRequests(id) {
  const base = API_BASE + "/orders/" + encodeURIComponent(id) + "/smart-pdf";
  return async function request(path, body, binary) {
    const options = body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : {};
    const controller = window.AbortController ? new AbortController() : null;
    if (controller) options.signal = controller.signal;
    const timeout = controller && setTimeout(() => controller.abort(), 45000);
    let res;
    try {
      res = await fetch(base + path, options);
    } finally {
      if (timeout) clearTimeout(timeout);
    }
    if (!res.ok) {
      const error = await res.json().catch(() => ({}));
      throw new Error(
        typeof error.detail === "string" ? error.detail : "Check the values and retry (" + res.status + ")."
      );
    }
    return binary ? res.blob() : res.json();
  };
}

function markInvoiceSaved(id) {
  const order = historyState.items.find((o) => String(o.id) === String(id));
  if (order) order.has_priced_pdf = true;
  renderOrdersList();
}

async function printEnhancedInvoice(file) {
  const id = file?.linked_order_id;
  if (!id || document.querySelector(".smart-layer")) return;
  const win = window.open("", "_blank");
  if (!win) {
    setTelegramFilesStatus("Allow pop-ups to print the enhanced invoice.");
    return;
  }
  win.opener = null;
  win.document.title = "Smart Invoice PDF";
  win.document.body.textContent = "Preparing the priced PDF…";
  const request = smartInvoiceRequests(id);
  try {
    const info = await request("/generate?prefer_saved=true", {});
    if (win.closed) return;
    if (!info.saved_id && !info.result) {
      win.close();
      return openSmartInvoice(id, info);
    }
    let token = info.saved_id;
    if (!token) {
      token = (await request("/save/" + info.result.id, {})).id;
      markInvoiceSaved(id);
    }
    const blob = await request("/file/" + token, null, true);
    if (win.closed) return;
    // Keep the PDF available in the popup if the browser blocks automatic printing.
    const doc = win.document;
    const link = doc.createElement("a");
    link.href = win.URL.createObjectURL(blob);
    link.textContent = "Open priced PDF in viewer";
    const frame = doc.createElement("iframe");
    frame.title = doc.title;
    frame.style.cssText = "display:block;width:100%;height:calc(100vh - 44px);border:0";
    frame.onload = () => {
      try {
        frame.contentWindow.focus();
        frame.contentWindow.print();
      } catch {
        win.location.replace(link.href);
      }
    };
    frame.src = link.href;
    doc.body.textContent = "";
    doc.body.append(link, frame);
  } catch (error) {
    if (!win.closed) win.close();
    setTelegramFilesStatus(error.message || "Could not print the enhanced invoice.");
    return;
  }
  try {
    await markTelegramFilePdfPrinted(file.id);
  } catch {
    setTelegramFilesStatus("Invoice opened, but the PDF printed status could not be saved.");
  }
}

async function openSmartInvoice(id, prepared) {
  const request = smartInvoiceRequests(id);
  const esc = escapeHtml;
  if (document.querySelector(".smart-layer")) return;
  const modal = document.createElement("div");
  modal.className = "smart-layer";
  modal.innerHTML = `<section role="dialog" aria-modal="true" aria-label="Smart Invoice PDF" class="smart-window">
    <header><div><strong>Smart Invoice PDF</strong><div class="muted" id="si-name">Matching rates and fitting calculations to the PDF…</div></div>
      <button class="btn small" id="si-close">Close</button></header>
    <div class="si-body"><div class="si-view">
      <div class="si-bar"><strong id="si-mode">Original · placement</strong>
      <button class="btn small" id="si-prev">‹ Prev</button><span id="si-count"></span><button class="btn small" id="si-next">Next ›</button>
      <button class="btn small" id="si-zoom">Zoom</button></div>
      <div class="si-scroll"><div id="si-paper"><img alt="Order PDF page" draggable="false"><div id="si-marks"></div></div></div>
    </div><aside><div class="si-fields"><div id="si-ready" hidden>
      <h3>Ready to print</h3><div class="si-bar"><button class="btn primary" id="si-print">Print</button>
      <button class="btn" id="si-download">Download PDF</button></div>
      <div id="si-breakdown"></div></div><fieldset id="si-edit"></fieldset><div id="si-history"></div></div>
      <footer><div id="si-note" role="status"></div><div class="si-bar"><strong id="si-total"></strong>
      <button class="btn small" id="si-back" hidden>Edit</button><button class="btn primary" id="si-main" hidden>Preview PDF</button></div></footer>
    </aside></div></section>`;
  document.body.appendChild(modal);
  const $ = (key) => modal.querySelector("#si-" + key);
  const img = modal.querySelector("img");
  const note = (message) => {
    $("note").textContent = message;
  };
  const fail = (error) => note(error.message || "Network error. Retry.");
  const button = (key, fn) => {
    $(key).onclick = fn;
  };
  let info,
    places,
    active = 0,
    page = 1,
    token = "",
    labels = [],
    timer,
    revision = 0,
    renderId = 0,
    url,
    busy = false;
  const urls = [];
  const pages = new Map(); // Keep a few original and preview pages only while this order is open.
  function close() {
    if (busy) return;
    clearTimeout(timer);
    window.removeEventListener("resize", marks);
    document.removeEventListener("keydown", escape);
    urls.forEach((u) => URL.revokeObjectURL(u));
    if (url) URL.revokeObjectURL(url);
    modal.remove();
  }
  function escape(e) {
    if (e.key === "Escape") close();
    if (e.key !== "Tab") return;
    const fields = Array.from(modal.querySelectorAll("button,input,select")).filter(
      (el) => el.offsetWidth && !el.matches(":disabled")
    );
    const first = fields[0],
      last = fields[fields.length - 1];
    if (document.activeElement === (e.shiftKey ? first : last)) {
      e.preventDefault();
      (e.shiftKey ? last : first).focus();
    }
  }
  button("close", close);
  $("close").focus();
  document.addEventListener("keydown", escape);

  async function output(row, win) {
    const blob = await request("/file/" + row.id, null, true);
    const link = URL.createObjectURL(blob);
    urls.push(link);
    if (win) {
      win.location.replace(link);
      note("Print from the PDF viewer at actual size.");
    } else {
      const a = document.createElement("a");
      a.href = link;
      a.download = "priced-" + id + "-" + row.id.slice(0, 8) + ".pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }
  }
  async function history() {
    const rows = await request("/history");
    if (!rows.length) return;
    $("history").innerHTML =
      "<strong>Saved PDFs</strong>" +
      rows
        .map(
          (row, i) => `
      <div class="si-record"><span>v${rows.length - i} · ${esc(new Date(row.saved * 1000).toLocaleString())} · ${esc(row.total)} ALL</span>
      <button class="btn small">Download</button><button class="btn small">Print</button></div>`
        )
        .join("");
    $("history")
      .querySelectorAll("button")
      .forEach((btn, i) => {
        btn.onclick = async () => {
          const row = rows[Math.floor(i / 2)];
          const win = i % 2 ? window.open("", "_blank") : null;
          try {
            if (i % 2 && !win) throw new Error("Allow pop-ups to print or use Download.");
            await output(row, win);
          } catch (error) {
            if (win) win.close();
            fail(error);
          }
        };
      });
  }
  const historyReady = history().catch(fail);
  try {
    info = prepared || (await request("/generate", {}));
  } catch (error) {
    $("name").textContent = "Order " + id;
    fail(error);
    return;
  }
  if (!modal.parentNode) return;
  $("name").textContent = [info.client, info.reference || "#" + id].filter(Boolean).join(" · ");
  places = info.places.concat([info.summary]);
  const count = info.groups.length;
  const missing = info.places.indexOf(null);
  active = missing < 0 ? 0 : missing;
  page = (places[active] && places[active].page) || info.groups[active].page || 1;
  if (!Number.isInteger(page) || page < 1 || page > info.pages.length) page = 1;
  const locationControls = (
    i
  ) => `<div class="si-bar"><button type="button" class="btn small" id="si-place${i}">Place</button>
    <label>Size <input type="number" min="8" max="18" value="${places[i] ? places[i].size : 12}" id="si-size${i}"></label></div>`;
  const buildNote = (g) =>
    g.approved_build
      ? `<div class="muted">Priced from approved order · ${esc(g.approved_build)}${g.pdf_key ? " · Original PDF · " + esc(g.pdf_key) : ""}</div>`
      : "";
  $("edit").innerHTML =
    info.groups
      .map((g, i) => {
        const rate = g.rates.customer || g.rates.all || "";
        return `<section class="si-item">
      <strong>${i + 1}. ${esc(g.glass)}</strong>${buildNote(g)}
      <div>${g.pieces} pcs · ${g.stated ? "Document" : "Extracted"} ${esc(g.area || "?")} m²</div>
      <div class="muted">Rows ${esc(g.extracted || "?")} · Geometry ${esc(g.geometry || "?")} m²</div>
      <div class="si-bar"><label>ALL / m² <input inputmode="decimal" id="si-rate${i}" value="${esc(rate)}"></label>
      <label>Override m² <input inputmode="decimal" placeholder="${esc(g.area)}" id="si-area${i}"></label>
      <strong id="si-sub${i}"></strong></div>
      <div id="si-source${i}" class="muted"></div>
      ${
        g.key
          ? `<label><input type="checkbox" id="si-remember${i}" ${g.remember_new ? "checked" : ""}> Remember this price for future orders</label>
      <select hidden id="si-scope${i}">${info.customer === "keli" ? '<option value="customer">KELI only</option>' : (info.customer ? '<option value="customer">This customer</option>' : "") + '<option value="all">All customers</option>'}</select>
      <div id="si-old${i}"></div>`
          : ""
      }
      ${locationControls(i)}<div id="si-review${i}"></div></section>`;
      })
      .join("") +
    `<div class="si-bar"><label>Charge / − discount <input inputmode="decimal" id="si-adjust" placeholder="0 ALL"></label>
    <label>Round each line <select id="si-round"><option value="1">1 ALL</option><option value="0.01">0.01 ALL</option></select></label></div>
    <div id="si-summary" hidden>Grand total ${locationControls(count)}</div>
    <p>Choose Place, then click clear space on the page. Drag to adjust.</p>
    <div id="si-assist"><button class="btn small" type="button" id="si-ai">Suggest missing positions with AI</button>
    <div class="muted">Uses only the displayed page. Check suggestions.</div></div>
    ${
      info.warnings.length
        ? `<div class="si-check">${info.warnings.map(esc).join("<br>")}<br>
    <label><input type="checkbox" id="si-check"> I checked the figures against the PDF</label></div>`
        : ""
    }`;
  const value = (k) => $(k).value.trim();
  function payload() {
    return {
      version: info.version,
      rounding: value("round"),
      adjustment: value("adjust"),
      summary: places[count],
      checked: !!($("check") && $("check").checked),
      entries: info.groups.map((g, i) => {
        const remember = $("remember" + i) && $("remember" + i).checked ? value("scope" + i) : "";
        return {
          display_area: g.area,
          rate: value("rate" + i),
          override: value("area" + i),
          place: places[i],
          remember,
          previous: g.rates[remember] || "",
        };
      }),
    };
  }
  function marks() {
    $("marks").innerHTML = "";
    if (token || !img.clientWidth) return;
    const scale = img.clientWidth / info.pages[page - 1][0];
    places.forEach((p, i) => {
      if (!p || p.page !== page || (i === count && $("summary").hidden)) return;
      const mark = document.createElement("span");
      mark.textContent = labels[i] || (i === count ? "Total" : "Group " + (i + 1));
      mark.dataset.index = i;
      mark.style.cssText =
        "left:" + p.x * scale + "px;top:" + p.y * scale + "px;font-size:" + p.size * scale + "px";
      $("marks").appendChild(mark);
    });
  }
  function controls() {
    $("assist").hidden = places.slice(0, count).every(Boolean);
    places.forEach((p, i) => {
      const btn = $("place" + i);
      btn.textContent = (active === i ? "Placing" : "Place") + (p ? " · p" + p.page : " · required");
      btn.classList.toggle("primary", active === i);
    });
    marks();
  }
  async function render() {
    const seq = ++renderId;
    $("prev").disabled = page <= 1;
    $("next").disabled = page >= info.pages.length;
    $("count").textContent = page + " / " + info.pages.length;
    $("mode").textContent = token ? "PDF preview" : "Original · placement";
    $("paper").style.visibility = "hidden";
    enableOutput();
    try {
      const path = "/page/" + page + "?version=" + info.version + "&token=" + token;
      const blob = pages.get(path) || (await request(path, null, true));
      pages.set(path, blob);
      if (pages.size > 4) pages.delete(pages.keys().next().value);
      if (seq !== renderId || !modal.parentNode) return;
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(blob);
      img.onload = () => {
        if (seq !== renderId) return;
        $("paper").style.visibility = "visible";
        enableOutput();
        marks();
      };
      img.onerror = () => {
        if (seq === renderId) {
          note("Could not display page. Retry.");
          $("zoom").textContent = "Retry";
        }
      };
      img.src = url;
    } catch (error) {
      fail(error);
      $("zoom").textContent = "Retry";
    }
  }
  button("prev", () => {
    page--;
    render();
  });
  button("next", () => {
    page++;
    render();
  });
  button("zoom", () => {
    if ($("zoom").textContent === "Retry") {
      $("zoom").textContent = "Zoom";
      render();
      return;
    }
    $("zoom").textContent = $("paper").classList.toggle("large") ? "Fit" : "Zoom";
    marks();
  });
  window.addEventListener("resize", marks);
  function rateSource(group, fallback) {
    return group.component_prices
      ? "KELI components · " + group.component_prices.join(" + ") + " = " + group.rates.customer + " ALL/m²"
      : fallback;
  }
  function refresh() {
    if (token) return;
    const seq = ++revision;
    clearTimeout(timer);
    note("");
    const d = payload();
    d.entries.forEach((e, i) => {
      const g = info.groups[i],
        match = g.rates.customer || g.rates.all;
      const source = !e.rate
        ? "Enter a price"
        : e.rate === match
          ? g.rates.customer
            ? rateSource(g, "Customer rate")
            : "Standard rate"
          : "Manual rate";
      $("source" + i).textContent = source + " · Billable " + (e.override || g.area || "?") + " m²";
      if ($("scope" + i)) {
        $("scope" + i).hidden = !e.remember;
        $("old" + i).textContent =
          e.remember && e.previous && e.previous !== e.rate
            ? "Saving replaces " + e.previous + " ALL/m²."
            : "";
      }
      $("sub" + i).textContent = "—";
    });
    $("total").textContent = "Total —";
    $("summary").hidden = count === 1 && !Number(d.adjustment.replace(",", "."));
    if (active === count && $("summary").hidden) active = 0;
    labels = [];
    controls();
    timer = setTimeout(async () => {
      try {
        const q = await request("/quote", d);
        if (seq !== revision || token) return;
        labels = q.labels;
        q.amounts.forEach((a, i) => ($("sub" + i).textContent = a ? a + " ALL" : "—"));
        $("total").textContent = q.total ? "Total " + q.total + " ALL" : "Total —";
        marks();
      } catch (e) {
        if (seq === revision) fail(e);
      }
    }, 120);
  }
  $("edit").oninput = refresh;
  $("edit").onchange = refresh;
  places.forEach((p, i) => {
    button("place" + i, () => {
      active = i;
      controls();
      note("Click the start of calculation " + (i + 1) + " on the desired page.");
    });
    $("size" + i).oninput = () => {
      if (places[i]) places[i].size = Number(value("size" + i));
    };
  });
  let drag;
  function move(e) {
    const rect = img.getBoundingClientRect(),
      size = info.pages[page - 1];
    const x = ((e.clientX - rect.left) * size[0]) / rect.width;
    const y = ((e.clientY - rect.top) * size[1]) / rect.height;
    return { x, y };
  }
  function start(e) {
    if (token || busy || e.button > 0) return;
    if (e.preventDefault) e.preventDefault();
    const i = e.target.dataset.index,
      pos = move(e);
    if (i != null) {
      active = Number(i);
      drag = { x: pos.x - places[i].x, y: pos.y - places[i].y };
    } else drag = { x: 0, y: 0 };
    update(e);
  }
  function update(e) {
    if (!drag || token || busy) return;
    const pos = move(e);
    places[active] = {
      page,
      x: Math.max(0, Math.round(pos.x - drag.x)),
      y: Math.max(0, Math.round(pos.y - drag.y)),
      size: Number(value("size" + active)),
    };
    controls();
    note("");
  }
  const paper = $("paper");
  paper.onmousedown = start;
  paper.onmousemove = update;
  paper.onmouseup = paper.onmouseleave = () => {
    drag = null;
  };
  paper.ontouchstart = (e) => {
    if (e.target.dataset.index != null) {
      e.preventDefault();
      start(e.touches[0]);
    }
  };
  paper.ontouchmove = (e) => {
    if (drag) {
      e.preventDefault();
      update(e.touches[0]);
    }
  };
  paper.ontouchend = paper.ontouchcancel = () => {
    drag = null;
  };
  button("ai", async () => {
    if (places.slice(0, count).every(Boolean)) {
      note("All groups already positioned.");
      return;
    }
    const target = page;
    $("ai").disabled = true;
    note("Checking page " + page + "…");
    try {
      const spots = await request("/assist/" + page + "?version=" + info.version, {});
      if (token || busy) return;
      let added = 0;
      info.groups.forEach((g, i) => {
        if (places[i] || !spots[i]) return;
        const s = spots[i];
        places[i] = { page: target, x: s.x, y: s.y, size: s.size };
        $("size" + i).value = s.size;
        $("review" + i).textContent = "AI suggestion · check page " + target + ". " + s.review;
        added++;
      });
      controls();
      note(added ? "Review suggested positions." : "No reliable suggestion. Place manually.");
    } catch (e) {
      note("AI unavailable. Place manually.");
    } finally {
      $("ai").disabled = false;
    }
  });
  function edit() {
    token = "";
    $("edit").hidden = $("edit").disabled = false;
    $("ready").hidden = $("back").hidden = true;
    $("main").hidden = false;
    $("main").textContent = "Generate PDF";
    refresh();
    render();
  }
  function enableOutput() {
    const locked = busy || paper.style.visibility === "hidden";
    $("main").disabled = $("print").disabled = $("download").disabled = locked;
    $("back").disabled = busy;
  }
  function ready(result) {
    token = result.id;
    $("edit").hidden = $("edit").disabled = true;
    $("ready").hidden = $("back").hidden = false;
    $("total").textContent = "Total " + result.total + " ALL";
    $("main").textContent = "Save PDF";
    $("breakdown").innerHTML =
      info.groups
        .map((g, i) => {
          const rate = g.rates.customer || g.rates.all;
          const source =
            value("rate" + i) !== rate
              ? "Manual price"
              : info.customer === "keli"
                ? esc(rateSource(g, "KELI rate"))
                : g.rates.customer
                  ? "Customer rate"
                  : "Standard rate";
          return `<div class="si-item"><strong>${esc(g.glass)}</strong>${buildNote(g)}
        <div>${g.pieces} pcs · ${source} · Page ${places[i].page}</div>
        <div class="muted">Document / rows ${esc(g.area || "?")} · Geometry ${esc(g.geometry || "?")} m²</div>
        <div class="si-sum">${esc(result.labels[i])} ALL</div></div>`;
        })
        .join("") +
      (result.labels.length > count ? "<strong>" + esc(result.labels[count]) + "</strong>" : "");
    note(info.groups.some((g, i) => $("remember" + i)?.checked)
      ? "Saving, printing or downloading will remember the selected rates."
      : "Print or download saves this version automatically.");
    page = places[0].page;
    $("ready").parentElement.scrollTop = 0;
    render();
    enableOutput();
  }
  button("back", edit);
  async function complete(action) {
    if (busy) return;
    const win = action === "print" ? window.open("", "_blank") : null;
    if (action === "print" && !win) {
      note("Allow pop-ups or use Download.");
      return;
    }
    busy = true;
    clearTimeout(timer);
    revision++;
    $("edit").disabled = true;
    enableOutput();
    try {
      if (!token) {
        note("Checking placement…");
        ready(await request("/preview", payload()));
      } else {
        const row = await request("/save/" + token, {});
        $("main").hidden = true;
        $("back").textContent = "New revision";
        $("back").onclick = () => {
          close();
          openSmartInvoice(id);
        };
        markInvoiceSaved(id);
        note("Saved to this order.");
        if (action !== "save") await output(row, win);
        await historyReady;
        await history();
      }
    } catch (error) {
      if (win && win.location.href === "about:blank") win.close();
      fail(error);
    } finally {
      busy = false;
      $("edit").disabled = !!token;
      enableOutput();
    }
  }
  button("main", () => complete("save"));
  button("print", () => complete("print"));
  button("download", () => complete("download"));
  if (info.result) ready(info.result);
  else {
    edit();
    note(info.missing[0] || "Please check the highlighted figures before generating.");
    const first = info.groups.findIndex((g) => !g.rates.customer && !g.rates.all);
    if (first >= 0) $("rate" + first).focus();
    else if ($("check")) $("check").focus();
  }
}

document.getElementById("si-import").onclick = async function () {
  const sheet = document.getElementById("si-sheet");
  const status = document.getElementById("si-import-result");
  this.disabled = true;
  try {
    const response = await fetch(API_BASE + "/api/smart-pdf/keli-prices", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sheet: sheet.value }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Could not import prices.");
    status.textContent = result.verified + " of 27 entries verified. " + result.added + " added." +
      (result.conflicts.length ? " Existing rates retained for " + result.conflicts.join(", ") : "");
    sheet.value = "";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    this.disabled = false;
  }
};
