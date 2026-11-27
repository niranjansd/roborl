// roborl studio: the app shell and the helpers every tab uses. Vanilla JS, no build step.
//
// A tab script (static/tabs/<id>.js) calls Studio.registerTab({id, mount(el, ctx), onShow?(el, ctx)}).
// mount() runs once, the first time the tab is opened; onShow() every time it becomes visible.
// Shared helpers (all on window.Studio):
//   api.get(url) / api.post(url, body)         -> parsed JSON (throws Error(message) on HTTP errors)
//   api.job(url, body, onProgress)             -> POST that returns {job}, then polls /api/jobs/<id> to the result
//   el(tag, attrs, ...children)                -> DOM element (attrs: class, style, on<event>, dataset, any attribute)
//   ui.decorForm(defaults, opts)               -> {el, value(), set(obj)}: title, caption, footer, theme, aspect, width
//   ui.jobBox()                                -> {el, run(url, body) -> Promise<result>}: progress bar + export cards
//   ui.exportCard(record)                      -> preview + size + download + copy path / caption
//   ui.toast(msg, kind), ui.copy(text), ui.fmtBytes(n), ui.modal(title, contentEl) -> {close()}
//   ui.seg(options, value, onChange)           -> segmented control
//   on(event, fn) / emit(event, data)          -> "exports-changed" fires after every finished export
//   settings                                   -> {handle, footer, theme}
(function () {
  "use strict";
  const Studio = (window.Studio = { tabs: {}, order: [], settings: {}, _listeners: {} });

  // ── DOM ──────────────────────────────────────────────────────────────────
  function el(tag, attrs, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
      else if (k === "dataset") Object.assign(e.dataset, v);
      else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
      else if (k === "html") e.innerHTML = v;
      else if (k in e && typeof v !== "string") e[k] = v;
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat(Infinity)) {
      if (c === null || c === undefined || c === false) continue;
      e.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
  }
  Studio.el = el;

  // ── events ───────────────────────────────────────────────────────────────
  Studio.on = (ev, fn) => (Studio._listeners[ev] = Studio._listeners[ev] || []).push(fn);
  Studio.emit = (ev, data) => (Studio._listeners[ev] || []).forEach((fn) => { try { fn(data); } catch (e) { console.error(e); } });

  // ── API ──────────────────────────────────────────────────────────────────
  async function handle(r) {
    let body = null;
    try { body = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
    return body;
  }
  const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
  Studio.api = {
    get: (url) => fetch(url).then(handle),
    post: (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify(body || {}) }).then(handle),
    async job(url, body, onProgress) {
      const r = await Studio.api.post(url, body);
      const job = r && r.job;
      if (!job) {  // an immediate result (e.g. a cached render): no job to poll
        if (r && (r.result !== undefined)) { Studio.emit("exports-changed", r.result); return r.result; }
        throw new Error("the server did not start a job");
      }
      refreshJobs();
      for (let delay = 300; ; delay = Math.min(1500, delay * 1.3)) {
        await sleep(delay);
        const j = await Studio.api.get(`/api/jobs/${job}`);
        if (onProgress) onProgress(j);
        if (j.state === "done") { refreshJobs(); Studio.emit("exports-changed", j.result); return j.result; }
        if (j.state === "error") { refreshJobs(); throw new Error(j.error || "job failed"); }
      }
    },
  };

  // ── UI helpers ───────────────────────────────────────────────────────────
  const ui = (Studio.ui = {});
  ui.fmtBytes = (n) => (n == null ? "" : n < 1024 ? `${n} B` : n < 1 << 20 ? `${(n / 1024).toFixed(0)} KB` : `${(n / (1 << 20)).toFixed(2)} MB`);
  ui.toast = (msg, kind) => {
    const t = el("div", { class: `toast ${kind || ""}` }, msg);
    document.getElementById("toasts").appendChild(t);
    setTimeout(() => t.remove(), kind === "bad" ? 8000 : 3500);
  };
  ui.copy = async (text, what) => {
    try { await navigator.clipboard.writeText(text); ui.toast(`Copied ${what || ""}`.trim(), "ok"); }
    catch (e) {  // clipboard API needs a secure context; localhost is one, but fall back anyway
      const ta = el("textarea", { style: { position: "fixed", opacity: 0 } }, text);
      document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); ui.toast("Copied", "ok");
    }
  };
  ui.modal = (title, content) => {
    const back = el("div", { class: "modal-back", onclick: (e) => { if (e.target === back) close(); } },
      el("div", { class: "card modal" }, el("div", { class: "row", style: { justifyContent: "space-between", alignItems: "center" } },
        el("h3", { style: { margin: 0 } }, title), el("button", { class: "ghost small", onclick: () => close() }, "close")),
        el("div", { style: { marginTop: "12px" } }, content)));
    function close() { back.remove(); }
    document.body.appendChild(back);
    return { close };
  };
  ui.seg = (options, value, onChange) => {
    const box = el("div", { class: "seg" });
    let cur = value;
    const render = () => [...box.children].forEach((b) => b.classList.toggle("on", b.dataset.v === String(cur)));
    for (const o of options) {
      const [v, label] = Array.isArray(o) ? o : [o, o];
      box.appendChild(el("button", { type: "button", dataset: { v: String(v) }, onclick: () => { cur = v; render(); onChange && onChange(v); } }, label));
    }
    render();
    box.value = () => cur;
    box.set = (v) => { cur = v; render(); };
    return box;
  };

  // Platform hints shown next to export sizes.
  ui.sizeHint = (rec) => {
    const mb = rec.bytes / (1 << 20);
    if (rec.kind === "gif") return mb > 15 ? "too big for X (15 MB GIF limit)" : mb > 5 ? "over 5 MB: slow on mobile, X app may refuse" : "GIF size OK";
    if (rec.kind === "mp4") return "MP4: best for X, LinkedIn, Bluesky, Threads";
    return "";
  };

  ui.exportCard = (rec) => {
    const media = rec.kind === "mp4"
      ? el("video", { class: "media", src: rec.url, controls: true, loop: true, muted: true, autoplay: true, playsinline: true })
      : el("img", { class: "media checker", src: rec.url, alt: rec.id, loading: "lazy" });
    const caption = rec.meta && (rec.meta.post || rec.meta.caption);
    return el("div", { class: "export" }, media,
      el("div", { class: "meta" },
        el("span", { class: "pill" }, rec.kind.toUpperCase()),
        el("span", {}, `${rec.w}×${rec.h}`),
        rec.frames > 1 ? el("span", {}, `${rec.frames} fr · ${rec.duration_s}s @ ${Math.round(rec.fps)} fps`) : null,
        el("b", {}, ui.fmtBytes(rec.bytes)),
        el("span", { class: "hint" }, ui.sizeHint(rec)),
        el("span", { class: "grow" }),
        el("a", { href: rec.url + "?download=1", download: rec.id }, el("button", { class: "small" }, "download")),
        el("button", { class: "ghost small", onclick: () => ui.copy(rec.file, "path") }, "copy path"),
        caption ? el("button", { class: "ghost small", onclick: () => ui.copy(caption, "caption") }, "copy text") : null,
        el("div", { class: "name mono" }, rec.file)));
  };

  ui.jobBox = () => {
    const bar = el("div"), msg = el("div", { class: "hint" }), out = el("div", { class: "col" });
    const prog = el("div", { class: "progress", style: { display: "none" } }, bar);
    const box = el("div", { class: "jobbox" }, prog, msg, out);
    return {
      el: box, out,
      async run(url, body) {
        prog.style.display = ""; bar.style.width = "2%"; msg.textContent = "starting…"; msg.className = "hint";
        try {
          const res = await Studio.api.job(url, body, (j) => { bar.style.width = `${Math.max(2, j.progress * 100)}%`; msg.textContent = j.message || j.state; });
          bar.style.width = "100%";
          const isExport = (x) => x && x.kind && x.file && x.url;  // an export record (studio/common.py save_export)
          const recs = res && Array.isArray(res.exports) ? res.exports.filter(isExport) : isExport(res) ? [res] : [];
          msg.textContent = recs.length ? `done: ${recs.length} export${recs.length > 1 ? "s" : ""}` : "done";
          recs.slice().reverse().forEach((r) => out.prepend(ui.exportCard(r)));
          setTimeout(() => (prog.style.display = "none"), 800);
          return res;
        } catch (e) {
          msg.textContent = e.message; msg.className = "hint bad"; prog.style.display = "none";
          ui.toast(e.message, "bad");
          throw e;
        }
      },
    };
  };

  // The framing every export shares (studio/common.py Decor).
  ui.decorForm = (defaults, opts) => {
    opts = opts || {};
    const d = Object.assign({ title: "", caption: "", footer: true, theme: Studio.settings.theme || "dark", aspect: "native", width: 960 }, defaults || {});
    const title = el("input", { type: "text", value: d.title, placeholder: "Title (optional)" });
    const caption = el("textarea", { rows: 2, placeholder: "Caption under the media (optional)" }, d.caption);
    const footer = el("input", { type: "checkbox", checked: !!d.footer });
    const theme = ui.seg([["dark", "dark"], ["light", "light"]], d.theme);
    const aspect = ui.seg(opts.aspects || [["native", "native"], ["1:1", "1:1"], ["4:5", "4:5"], ["16:9", "16:9"], ["9:16", "9:16"]], d.aspect);
    const width = el("input", { type: "number", min: 240, max: 2160, step: 40, value: d.width, style: { width: "90px" } });
    const footHint = el("span", { class: "hint" });
    const syncFoot = () => (footHint.textContent = [Studio.settings.handle, Studio.settings.footer].filter(Boolean).join(" · ") || "(set your handle in settings)");
    syncFoot(); Studio.on("settings-changed", syncFoot);
    const form = el("div", { class: "col" },
      el("label", { class: "f" }, "Title", title),
      el("label", { class: "f" }, "Caption", caption),
      el("div", { class: "row", style: { alignItems: "center" } },
        el("label", { class: "f inline" }, footer, "footer"), footHint),
      el("div", { class: "row", style: { alignItems: "flex-end" } },
        el("label", { class: "f" }, "Theme", theme),
        el("label", { class: "f" }, "Aspect", aspect),
        el("label", { class: "f" }, "Width px", width)));
    return {
      el: form,
      value: () => ({ title: title.value, caption: caption.value, footer: footer.checked, theme: theme.value(),
                      aspect: aspect.value(), width: +width.value || 960 }),
      set(o) {
        if ("title" in o) title.value = o.title; if ("caption" in o) caption.value = o.caption;
        if ("footer" in o) footer.checked = !!o.footer; if ("theme" in o) theme.set(o.theme);
        if ("aspect" in o) aspect.set(o.aspect); if ("width" in o) width.value = o.width;
      },
    };
  };

  // ── tabs ─────────────────────────────────────────────────────────────────
  Studio.registerTab = (def) => {
    const t = Studio.tabs[def.id] || {};
    Object.assign(t, def, { registered: true });
    Studio.tabs[def.id] = t;
    if (t.pane && location.hash.slice(1) === def.id) show(def.id);
  };

  function show(id) {
    const t = Studio.tabs[id];
    if (!t) return;
    for (const [k, v] of Object.entries(Studio.tabs)) {
      v.pane && v.pane.classList.toggle("active", k === id);
      v.button && v.button.classList.toggle("active", k === id);
    }
    if (location.hash.slice(1) !== id) history.replaceState(null, "", `#${id}`);
    if (t.error) { t.pane.innerHTML = ""; t.pane.appendChild(el("div", { class: "card bad" }, `This tab failed to load on the server: ${t.error}`)); return; }
    if (!t.registered) { t.pane.innerHTML = '<p class="muted pad">Loading…</p>'; return; }
    const ctx = { tab: t, settings: Studio.settings };
    if (!t.mounted) {
      t.mounted = true; t.pane.innerHTML = "";
      try { t.mount(t.pane, ctx); } catch (e) { console.error(e); t.pane.appendChild(el("div", { class: "card bad" }, String(e))); }
    }
    if (t.onShow) try { t.onShow(t.pane, ctx); } catch (e) { console.error(e); }
  }
  Studio.show = show;

  async function refreshJobs() {
    try {
      const { jobs } = await Studio.api.get("/api/jobs");
      const live = jobs.filter((j) => j.state === "running" || j.state === "queued").length;
      document.getElementById("jobs-count").textContent = live ? `(${live})` : "";
      return jobs;
    } catch (e) { return []; }
  }
  Studio.refreshJobs = refreshJobs;

  function settingsModal() {
    const s = Studio.settings;
    const handle = el("input", { type: "text", value: s.handle || "", placeholder: "@you" });
    const footer = el("input", { type: "text", value: s.footer || "" });
    const theme = ui.seg([["dark", "dark"], ["light", "light"]], s.theme || "dark");
    const m = ui.modal("Settings", el("div", { class: "col" },
      el("label", { class: "f" }, "Handle (printed in every export's footer)", handle),
      el("label", { class: "f" }, "Footer text", footer),
      el("label", { class: "f" }, "Default theme for new exports", theme),
      el("div", { class: "row" }, el("button", { onclick: async () => {
        Studio.settings = await Studio.api.post("/api/settings", { handle: handle.value, footer: footer.value, theme: theme.value() });
        Studio.emit("settings-changed", Studio.settings); ui.toast("Saved", "ok"); m.close();
      } }, "save"))));
  }

  function jobsModal() {
    const list = el("div", { class: "col" }, el("p", { class: "muted" }, "Loading…"));
    ui.modal("Background renders", list);
    refreshJobs().then((jobs) => {
      list.innerHTML = "";
      if (!jobs.length) list.appendChild(el("p", { class: "muted" }, "No renders yet in this server session."));
      for (const j of jobs)
        list.appendChild(el("div", { class: "card" }, el("div", { class: "row", style: { justifyContent: "space-between" } },
          el("b", {}, j.title || j.id), el("span", { class: `pill ${j.state === "done" ? "ok" : j.state === "error" ? "bad" : ""}` }, j.state)),
          el("div", { class: "hint" }, j.error || j.message)));
    });
  }

  async function boot() {
    try { Studio.settings = await Studio.api.get("/api/settings"); } catch (e) { Studio.settings = {}; }
    const { tabs } = await Studio.api.get("/api/tabs");
    const bar = document.getElementById("tabbar"), main = document.getElementById("main");
    main.innerHTML = "";
    for (const t of tabs) {
      const rec = (Studio.tabs[t.id] = Object.assign(Studio.tabs[t.id] || {}, t));
      rec.pane = main.appendChild(el("section", { class: `tabpane tab-${t.id}` }));
      rec.button = bar.appendChild(el("button", { class: t.error ? "broken" : "", title: t.error || t.blurb || "", onclick: () => show(t.id) }, t.title));
      Studio.order.push(t.id);
      if (t.js && !t.error) document.body.appendChild(el("script", { src: `/static/tabs/${t.id}.js` }));
    }
    document.getElementById("settings-btn").onclick = settingsModal;
    document.getElementById("jobs-btn").onclick = jobsModal;
    window.addEventListener("hashchange", () => show(location.hash.slice(1)));
    const first = location.hash.slice(1) || (tabs[0] && tabs[0].id);
    if (first) show(first);
    refreshJobs();
  }
  document.addEventListener("DOMContentLoaded", boot);
})();
