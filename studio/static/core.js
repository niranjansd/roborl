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
    if (rec.kind === "svg") return "SVG: vector, sharp at any size (for a blog or slides; social sites want PNG)";
    return "";
  };

  // ── zoom: a full-screen viewer and inline zoom panes ────────────────────
  // Zoom changes the element's layout size (width/height), never a CSS transform: the browser then re-rasterises an
  // SVG at every scale, so vector renders stay sharp however far you zoom. Scale 1 = one pixel of the first source per
  // CSS pixel ("100%"); a sharper source swapped in later (hiSrc) keeps the same scale and view.
  const zoom = (ui.zoom = {});
  const isVideo = (src, kind) => kind ? kind === "video" : /\.(mp4|webm)(\?|#|$)/i.test(String(src || ""));
  const natSize = (m) => m.tagName === "VIDEO" ? [m.videoWidth, m.videoHeight] : [m.naturalWidth, m.naturalHeight];

  // The zoom/pan engine shared by the viewer and the inline panes. box: the clipping container; media: img/video.
  function zoomer(box, media, o) {
    o = Object.assign({ wheel: "always", maxScale: 16, onClick: null, onChange: null, fitMax: Infinity }, o || {});
    const st = { s: 1, x: 0, y: 0, w: 0, h: 0, fit: 1, atFit: true };
    media.style.position = "absolute"; media.style.maxWidth = "none"; media.style.maxHeight = "none";
    media.draggable = false;
    const bw = () => box.clientWidth, bh = () => box.clientHeight;
    function clamp() {
      const mw = st.w * st.s, mh = st.h * st.s;
      st.x = mw <= bw() ? (bw() - mw) / 2 : Math.min(0, Math.max(bw() - mw, st.x));
      st.y = mh <= bh() ? (bh() - mh) / 2 : Math.min(0, Math.max(bh() - mh, st.y));
    }
    function apply() {
      clamp();
      Object.assign(media.style, { width: `${st.w * st.s}px`, height: `${st.h * st.s}px`, left: `${st.x}px`, top: `${st.y}px` });
      // past 3x a raster image is mostly interpolation: show its pixels honestly (SVGs are unaffected)
      media.style.imageRendering = st.s > 3 ? "pixelated" : "auto";
      o.onChange && o.onChange(api);
    }
    function computeFit() { st.fit = st.w && st.h ? Math.min(bw() / st.w, bh() / st.h, o.fitMax) : 1; }
    const api = {
      get scale() { return st.s; }, get fitScale() { return st.fit; }, get atFit() { return st.atFit; },
      ready() { const [w, h] = natSize(media); if (w && h && !st.w) { st.w = w; st.h = h; api.fit(); } return !!st.w; },
      setBase(w, h) { st.w = w; st.h = h; api.fit(); },
      fit() { computeFit(); st.s = st.fit; st.atFit = true; apply(); },
      actual(cx, cy) { api.zoomTo(1, cx, cy); },
      zoomTo(ns, cx, cy) {
        if (!st.w) return;
        ns = Math.max(Math.min(st.fit, 1) * 0.5, Math.min(o.maxScale, ns));
        cx = cx ?? bw() / 2; cy = cy ?? bh() / 2;
        st.x = cx - (cx - st.x) * (ns / st.s); st.y = cy - (cy - st.y) * (ns / st.s);
        st.s = ns; st.atFit = Math.abs(ns - st.fit) < 1e-3; apply();
      },
      zoomBy(f, cx, cy) { api.zoomTo(st.s * f, cx, cy); },
      panBy(dx, dy) { st.x += dx; st.y += dy; apply(); },
      relayout() { computeFit(); if (st.atFit) st.s = st.fit; apply(); },
      // swap in another source (a sharper render) without moving the view
      swap(src) { return new Promise((res, rej) => { const im = new Image(); im.onload = () => { media.src = src; res(); }; im.onerror = rej; im.src = src; }); },
      destroy() { ro.disconnect(); box.removeEventListener("wheel", onWheel); },
    };
    const rel = (e) => { const r = box.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    function onWheel(e) {
      const zoomGesture = o.wheel === "always" || e.ctrlKey || e.metaKey;  // trackpad pinch arrives as ctrl+wheel
      // normalise: line-mode wheels (Firefox) report ~3 per notch, pixel-mode ~100; a trackpad pinch arrives as
      // ctrl+wheel with small pixel deltas. Aim for ~1.25x per mouse notch and a smooth pinch.
      const k = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      const dy = Math.max(-150, Math.min(150, e.deltaY * k)), dx = e.deltaX * k;
      if (zoomGesture) {
        e.preventDefault();
        const [cx, cy] = rel(e);
        const pinch = e.ctrlKey && e.deltaMode === 0 && Math.abs(e.deltaY) < 25;
        api.zoomBy(Math.exp(-dy * (pinch ? 0.012 : 0.0022)), cx, cy);
      } else if (!st.atFit) {  // inline pane, zoomed in: plain wheel pans; at fit the page scrolls as usual
        e.preventDefault(); api.panBy(-dx, -dy);
      }
    }
    box.addEventListener("wheel", onWheel, { passive: false });
    const ptrs = new Map(); let moved = 0, pinch = null;
    box.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || e.target.closest(".zoom-ui")) return;
      box.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); moved = 0;
      if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), s: st.s }; }
      box.classList.add("grabbing");
    });
    box.addEventListener("pointermove", (e) => {
      if (!ptrs.has(e.pointerId)) return;
      const [px, py] = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      if (ptrs.size === 2 && pinch) {
        const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        const r = box.getBoundingClientRect();
        api.zoomTo(pinch.s * d / pinch.d, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top); moved += 10; return;
      }
      moved += Math.abs(e.clientX - px) + Math.abs(e.clientY - py);
      if (!st.atFit || o.wheel === "always") api.panBy(e.clientX - px, e.clientY - py);
    });
    const up = (e) => {
      if (!ptrs.has(e.pointerId)) return;
      ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = null;
      if (!ptrs.size) box.classList.remove("grabbing");
      if (!ptrs.size && moved < 5 && o.onClick && !e.target.closest(".zoom-ui")) o.onClick(e);
    };
    box.addEventListener("pointerup", up); box.addEventListener("pointercancel", up);
    box.addEventListener("dblclick", (e) => {
      if (e.target.closest(".zoom-ui")) return;
      const [cx, cy] = rel(e);
      if (o.wheel === "always") (st.atFit && st.fit < 0.999 ? api.actual(cx, cy) : (st.atFit ? api.zoomTo(2, cx, cy) : api.fit()));
      else api.fit();
    });
    const ro = new ResizeObserver(() => st.w && api.relayout()); ro.observe(box);
    const onReady = () => api.ready();
    media.addEventListener(media.tagName === "VIDEO" ? "loadedmetadata" : "load", onReady);
    api.ready();
    return api;
  }

  // Full-screen viewer. opts: {src, hiSrc (url | () => url | Promise), kind, title, download}
  zoom.open = (opts) => {
    opts = typeof opts === "string" ? { src: opts } : Object.assign({}, opts);
    const video = isVideo(opts.src, opts.kind);
    const media = video
      ? el("video", { src: opts.src, autoplay: true, loop: true, muted: true, playsinline: true })
      : el("img", { src: opts.src, alt: opts.title || "" });
    const stage = el("div", { class: "zoom-stage" }, media);
    const pct = el("span", { class: "zoom-pct mono" }, "");
    const sharp = el("span", { class: "pill", style: { display: "none" } }, "");
    const btn = (label, title, fn) => el("button", { class: "ghost small", title, onclick: fn }, label);
    let z = null;
    const bar = el("div", { class: "zoom-bar zoom-ui" },
      el("b", { class: "zoom-title" }, opts.title || ""), sharp, el("span", { class: "grow" }), pct,
      btn("−", "zoom out (-)", () => z.zoomBy(1 / 1.25)), btn("+", "zoom in (+)", () => z.zoomBy(1.25)),
      btn("fit", "fit to screen (0)", () => z.fit()), btn("100%", "one image pixel per screen pixel (1)", () => z.actual()),
      video ? btn("⏯", "play / pause (space)", () => (media.paused ? media.play() : media.pause())) : null,
      el("a", { href: opts.download || opts.src, target: "_blank", rel: "noopener" }, btn("open ↗", "open the file in a new tab", () => {})),
      btn("✕", "close (Esc)", () => close()));
    const hint = el("div", { class: "zoom-hint zoom-ui" }, "scroll or pinch to zoom · drag to pan · double-click: 100% / fit · Esc to close");
    const back = el("div", { class: "zoom-back" }, bar, stage, hint);
    document.body.appendChild(back);
    document.body.style.overflow = "hidden";
    z = zoomer(stage, media, { wheel: "always", maxScale: 32, onChange: (a) => (pct.textContent = `${Math.round(a.scale * 100)}%`) });
    const key = (e) => {
      if (e.key === "Escape") close();
      else if (e.key === "+" || e.key === "=") z.zoomBy(1.25);
      else if (e.key === "-" || e.key === "_") z.zoomBy(1 / 1.25);
      else if (e.key === "0") z.fit();
      else if (e.key === "1") z.actual();
      else if (e.key.startsWith("Arrow")) z.panBy(e.key === "ArrowLeft" ? 80 : e.key === "ArrowRight" ? -80 : 0, e.key === "ArrowUp" ? 80 : e.key === "ArrowDown" ? -80 : 0);
      else if (e.key === " " && video) { e.preventDefault(); media.paused ? media.play() : media.pause(); }
      else return;
      e.preventDefault();
    };
    document.addEventListener("keydown", key);
    function close() { document.removeEventListener("keydown", key); z.destroy(); back.remove(); document.body.style.overflow = ""; }
    if (opts.hiSrc && !video) {
      Promise.resolve(typeof opts.hiSrc === "function" ? opts.hiSrc() : opts.hiSrc).then((hi) => {
        if (!hi || !document.body.contains(back)) return;
        sharp.style.display = ""; sharp.textContent = "loading sharp version…";
        return z.swap(hi).then(() => { sharp.textContent = /svg/i.test(hi) ? "vector: sharp at any zoom" : "full resolution"; sharp.className = "pill ok"; });
      }).catch(() => { sharp.textContent = "sharp version failed; showing the preview"; sharp.className = "pill bad"; });
    }
    return { close, zoomer: z };
  };

  // Make an element open the viewer on click. opts: object or () => object (evaluated at click time).
  zoom.attach = (target, opts) => {
    target.classList.add("zoomable");
    target.addEventListener("click", (e) => {
      if (e.defaultPrevented) return;
      const o = typeof opts === "function" ? opts(e) : Object.assign({ src: target.currentSrc || target.src }, opts || {});
      if (o) zoom.open(o);
    });
    return target;
  };

  // A small "expand" button over a wrapper (position: relative), for media whose own clicks do something else.
  zoom.button = (wrapper, opts) => {
    wrapper.classList.add("zoom-wrap");
    const b = el("button", { class: "zoom-expand zoom-ui", title: "expand: zoom and pan full screen", type: "button",
      onclick: (e) => { e.stopPropagation(); zoom.open(typeof opts === "function" ? opts() : opts); } }, "⤢");
    wrapper.appendChild(b);
    return b;
  };

  // Inline zoom inside a container: ctrl/⌘+scroll or pinch zooms, drag pans once zoomed, plain scroll pans when
  // zoomed (and scrolls the page at fit), double-click resets. Overlay buttons: − + fit, and ⤢ (opens the viewer).
  // opts: {maxHeight (px or "70vh"), expand: viewer opts or () => opts, onClick}
  ui.zoomPane = (container, media, opts) => {
    opts = opts || {};
    container.classList.add("zoom-pane");
    if (media.parentNode !== container) container.appendChild(media);
    // The media is absolutely positioned, so the pane sizes itself: the media's aspect at the pane's width, capped at
    // maxHeight (px, or a CSS length like "78vh"; default 78vh).
    const maxPx = () => {
      const m = opts.maxHeight ?? "78vh";
      if (typeof m === "number") return m;
      const v = parseFloat(m);
      return /vh$/.test(m) ? window.innerHeight * v / 100 : v;
    };
    let ar = 0;
    const size = () => { if (ar) container.style.height = `${Math.round(Math.min(container.clientWidth / ar, maxPx()))}px`; };
    const label = el("span", { class: "zoom-pct mono" }, "");
    const z = zoomer(container, media, { wheel: "modifier", fitMax: 1e9, maxScale: 16, onClick: opts.onClick || null,
      onChange: (a) => { label.textContent = a.atFit ? "" : `${Math.round(a.scale * 100)}%`; container.classList.toggle("zoomed", !a.atFit); } });
    const ctl = el("div", { class: "zoom-ctl zoom-ui" }, label,
      el("button", { type: "button", title: "zoom out", onclick: () => z.zoomBy(1 / 1.3) }, "−"),
      el("button", { type: "button", title: "zoom in (or ctrl/⌘ + scroll, or pinch)", onclick: () => z.zoomBy(1.3) }, "+"),
      el("button", { type: "button", title: "fit", onclick: () => z.fit() }, "fit"),
      opts.expand ? el("button", { type: "button", title: "expand full screen", onclick: () => zoom.open(typeof opts.expand === "function" ? opts.expand() : opts.expand) }, "⤢") : null);
    container.appendChild(ctl);
    // a new image (e.g. a re-rendered preview): keep the user's zoom and pan if its shape is unchanged, else refit
    function refresh() {
      const [w, h] = natSize(media);
      if (!w || !h) return;
      if (!ar || Math.abs(w / h - ar) > 1e-3) { ar = w / h; size(); z.setBase(w, h); }
    }
    media.addEventListener(media.tagName === "VIDEO" ? "loadedmetadata" : "load", refresh);
    const onResize = () => { size(); };
    window.addEventListener("resize", onResize);
    refresh();
    return { reset: () => z.fit(), refresh, zoomer: z,
             destroy: () => { z.destroy(); ctl.remove(); window.removeEventListener("resize", onResize); } };
  };

  ui.exportCard = (rec) => {
    const media = rec.kind === "mp4"
      ? el("video", { class: "media", src: rec.url, controls: true, loop: true, muted: true, autoplay: true, playsinline: true })
      : el("img", { class: "media checker", src: rec.url, alt: rec.id, loading: "lazy" });
    const caption = rec.meta && (rec.meta.post || rec.meta.caption);
    const wrap = el("div", { class: "export-media" }, media);
    const full = { src: rec.url, kind: rec.kind === "mp4" ? "video" : "image", title: rec.id, download: rec.url + "?download=1" };
    zoom.button(wrap, full);
    if (rec.kind !== "mp4") zoom.attach(media, full);  // a video's own clicks are its controls: use the ⤢ button
    return el("div", { class: "export" }, wrap,
      el("div", { class: "meta" },
        el("span", { class: "pill" }, rec.kind.toUpperCase()),
        rec.w ? el("span", {}, `${rec.w}×${rec.h}`) : null,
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
