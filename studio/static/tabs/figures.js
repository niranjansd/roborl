// Figures: reframe report figures for social media. Gallery (grouped by topic, searchable) on the left; on the right,
// Reframe (drag-to-crop, Decor, card mode, live preview, PNG export) or Carousel (numbered PNG set + slideshow).
(function () {
  "use strict";
  const { el, ui, api } = Studio;

  const CSS = `
  .tab-figures .fig-layout { display: grid; grid-template-columns: 400px minmax(0, 1fr); gap: 16px; align-items: start; }
  @media (max-width: 1100px) { .tab-figures .fig-layout { grid-template-columns: 1fr; } }
  .tab-figures .fig-gallery { position: sticky; top: 64px; max-height: calc(100vh - 84px); overflow: auto; padding-right: 4px; }
  .tab-figures .fig-search { width: 100%; margin-bottom: 8px; }
  .tab-figures .fig-group h4 { margin: 14px 0 6px; font-size: 12px; letter-spacing: .3px; text-transform: uppercase; color: var(--muted);
    display: flex; justify-content: space-between; gap: 8px; }
  .tab-figures .fig-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .tab-figures .fig-thumb { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; cursor: pointer;
    position: relative; display: flex; flex-direction: column; }
  .tab-figures .fig-thumb:hover { border-color: var(--accent); }
  .tab-figures .fig-thumb.cur { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .tab-figures .fig-thumb img { width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #fff; display: block; }
  .tab-figures .fig-thumb .t { padding: 6px 8px 8px; font-size: 11px; line-height: 1.35; display: flex; flex-direction: column; gap: 3px; }
  .tab-figures .fig-thumb .nm { color: var(--fg); font-weight: 600; word-break: break-all; }
  .tab-figures .fig-thumb .cp { color: var(--muted); display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
  .tab-figures .fig-thumb .rp { color: var(--accent); font-size: 10px; }
  .tab-figures .fig-thumb .sel { position: absolute; top: 5px; right: 5px; width: 26px; height: 26px; padding: 0; border-radius: 50%;
    font-size: 13px; background: rgba(11,13,17,.75); color: var(--fg); border: 1px solid var(--line); }
  .tab-figures .fig-thumb .sel.on { background: var(--accent); color: #051018; border-color: var(--accent); font-weight: 700; }
  .tab-figures .fig-edit { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; align-items: start; }
  @media (max-width: 1400px) { .tab-figures .fig-edit { grid-template-columns: 1fr; } }
  .tab-figures .crop-stage { position: relative; user-select: none; touch-action: none; cursor: crosshair; background: #fff;
    border-radius: 8px; overflow: hidden; line-height: 0; }
  .tab-figures .crop-stage img { width: 100%; display: block; pointer-events: none; }
  .tab-figures .crop-box { position: absolute; border: 2px solid var(--accent); box-shadow: 0 0 0 9999px rgba(8,10,14,.55);
    cursor: move; display: none; }
  .tab-figures .crop-box.on { display: block; }
  .tab-figures .preview-wrap { background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 10px; text-align: center; min-height: 120px; }
  .tab-figures .preview-wrap img { max-width: 100%; max-height: 72vh; display: inline-block; border-radius: 4px; }
  .tab-figures .preview-wrap.busy img { opacity: .55; }
  .tab-figures .strip { display: flex; gap: 10px; overflow-x: auto; padding: 4px 2px 10px; }
  .tab-figures .strip img { height: 340px; border-radius: 4px; flex: none; }
  .tab-figures .slide-row { display: grid; grid-template-columns: 22px 92px minmax(0, 1fr) auto; gap: 8px; align-items: center;
    padding: 6px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
  .tab-figures .slide-row img { width: 92px; height: 52px; object-fit: contain; background: #fff; border-radius: 4px; }
  .tab-figures .slide-row textarea { min-height: 64px; font-size: 12px; }
  .tab-figures .slide-row .n { font-weight: 700; color: var(--accent); text-align: center; }
  .tab-figures .opts { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: flex-end; }
  .tab-figures .meta-line { font-size: 12px; color: var(--muted); line-height: 1.5; }
  .tab-figures .meta-line b { color: var(--fg); font-weight: 600; }
  `;

  const LS = "studio.figures.v1";
  const load = () => { try { return JSON.parse(localStorage.getItem(LS) || "{}"); } catch (e) { return {}; } };
  const store = (o) => { try { localStorage.setItem(LS, JSON.stringify(o)); } catch (e) { /* private window */ } };
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const ASPECTS = [["native", "native"], ["1:1", "1:1"], ["4:5", "4:5"], ["16:9", "16:9"]];

  Studio.registerTab({
    id: "figures",
    mount(root) {
      root.appendChild(el("style", {}, CSS));
      const saved = load();
      const S = {
        figs: {}, groups: [], cur: saved.cur || null, mode: saved.mode || "reframe",
        crops: saved.crops || {}, captions: saved.captions || {}, sel: saved.sel || [],
      };
      const persist = () => store({ cur: S.cur, mode: S.mode, crops: S.crops, captions: S.captions, sel: S.sel });

      // ── gallery ──────────────────────────────────────────────────────────
      const search = el("input", { type: "search", class: "fig-search", placeholder: "Search name, caption, report…" });
      const count = el("div", { class: "hint" });
      const groupsEl = el("div");
      const gallery = el("div", { class: "fig-gallery" }, search, count, groupsEl);
      search.addEventListener("input", () => renderGallery());

      function matches(f, q) {
        if (!q) return true;
        const hay = [f.name, f.caption, f.topic_label, f.topic, ...(f.reports || []), ...(f.refs || []).map((r) => r.tab)].join(" ").toLowerCase();
        return q.split(/\s+/).every((w) => hay.includes(w));
      }
      function renderGallery() {
        const q = search.value.trim().toLowerCase();
        groupsEl.innerHTML = "";
        let n = 0;
        for (const g of S.groups) {
          const shown = g.figures.filter((f) => matches(f, q));
          if (!shown.length) continue;
          n += shown.length;
          const grid = el("div", { class: "fig-grid" });
          for (const f of shown) grid.appendChild(thumbCard(f));
          groupsEl.appendChild(el("div", { class: "fig-group" },
            el("h4", {}, el("span", {}, g.label), el("span", {}, String(shown.length))), grid));
        }
        count.textContent = `${n} of ${Object.keys(S.figs).length} figures` + (S.sel.length ? ` · ${S.sel.length} in carousel` : "");
        if (!n) groupsEl.appendChild(el("p", { class: "muted" }, "No figure matches."));
      }
      function thumbCard(f) {
        const inSel = S.sel.includes(f.id);
        const selBtn = el("button", { class: `sel ${inSel ? "on" : ""}`, title: inSel ? "Remove from carousel" : "Add to carousel",
          onclick: (e) => { e.stopPropagation(); toggleSel(f.id); } }, inSel ? String(S.sel.indexOf(f.id) + 1) : "+");
        return el("div", { class: `fig-thumb ${S.cur === f.id && S.mode === "reframe" ? "cur" : ""}`, title: f.caption,
          onclick: () => { if (S.mode === "carousel") toggleSel(f.id); else openFig(f.id); } },
          el("img", { src: f.thumb, alt: f.name, loading: "lazy" }), selBtn,
          el("div", { class: "t" }, el("span", { class: "nm" }, f.name), el("span", { class: "cp" }, f.caption),
            f.reports && f.reports.length ? el("span", { class: "rp" }, f.reports.join(" · ")) : el("span", { class: "rp muted" }, "not in a report")));
      }
      function toggleSel(id) {
        const i = S.sel.indexOf(id);
        if (i >= 0) S.sel.splice(i, 1); else S.sel.push(id);
        persist(); renderGallery(); renderSlides(); modeSeg.querySelector('[data-v="carousel"]').textContent = `Carousel (${S.sel.length})`;
        schedCarousel();
      }

      // ── reframe ──────────────────────────────────────────────────────────
      const img = el("img", { alt: "" });
      const box = el("div", { class: "crop-box" });
      const stage = el("div", { class: "crop-stage" }, img, box);
      if (ui.zoom) ui.zoom.button(stage, () => ({ src: img.src, title: `${S.cur || "figure"} (original, full resolution)` }));
      const cropInfo = el("div", { class: "meta-line" });
      const figInfo = el("div", { class: "meta-line" });
      const resetCrop = el("button", { class: "ghost small", onclick: () => { delete S.crops[S.cur]; persist(); drawBox(); schedPreview(); } }, "reset crop");

      const decor = ui.decorForm({ width: 1080, aspect: "4:5" }, { aspects: ASPECTS });
      const cardSeg = ui.seg([["card", "card"], ["plain", "plain"]], "card", () => schedPreview());
      const padSeg = ui.seg([["tight", "tight"], ["normal", "normal"], ["roomy", "roomy"]], "normal", () => schedPreview());
      const trimBox = el("input", { type: "checkbox", checked: true, onchange: () => schedPreview() });
      decor.el.addEventListener("input", () => schedPreview());
      decor.el.addEventListener("click", (e) => { if (e.target.closest(".seg button")) schedPreview(); });

      const prevImg = el("img", { alt: "preview" });
      const exportWidth = () => Math.max(200, Math.min(2160, +(decor.value().width) || 1080));
      if (ui.zoom) ui.zoom.attach(prevImg, () => ({ src: prevImg.src, title: `${S.cur} (as it will export)`,
        hiSrc: async () => (await api.post("/api/figures/preview", { ...body(), mode: "single", width: exportWidth() })).url }));
      const prevWrap = el("div", { class: "preview-wrap" }, el("p", { class: "muted" }, "Pick a figure on the left."));
      const prevInfo = el("div", { class: "hint" });
      const job = ui.jobBox();
      const exportBtn = el("button", { onclick: () => doExport() }, "Export PNG");

      const reframePane = el("div", { class: "col" },
        el("div", { class: "fig-edit" },
          el("div", { class: "col" },
            el("div", { class: "card col" }, el("h3", {}, "Source: drag to crop"), stage,
              el("div", { class: "row", style: { alignItems: "center", justifyContent: "space-between" } }, cropInfo, resetCrop), figInfo),
            el("div", { class: "card col" }, el("h3", {}, "Framing"), decor.el,
              el("div", { class: "opts" },
                el("label", { class: "f" }, "Mode", cardSeg),
                el("label", { class: "f" }, "Card padding", padSeg),
                el("label", { class: "f inline" }, trimBox, "trim white margin")))),
          el("div", { class: "col" },
            el("div", { class: "card col" }, el("h3", {}, "Preview"), prevWrap, prevInfo,
              el("div", { class: "row" }, exportBtn)),
            job.el)));

      function curCrop() { return S.crops[S.cur] || null; }
      function drawBox() {
        const c = curCrop();
        if (!c) { box.classList.remove("on"); cropInfo.textContent = "no crop: the whole figure"; return; }
        box.classList.add("on");
        Object.assign(box.style, { left: `${c.x0 * 100}%`, top: `${c.y0 * 100}%`, width: `${(c.x1 - c.x0) * 100}%`, height: `${(c.y1 - c.y0) * 100}%` });
        const f = S.figs[S.cur];
        cropInfo.textContent = f ? `crop ${Math.round((c.x1 - c.x0) * f.w)}×${Math.round((c.y1 - c.y0) * f.h)} px of ${f.w}×${f.h}` : "";
      }
      // drag to crop: new box outside the current one, move it from inside
      let drag = null;
      const pos = (e) => {
        const r = img.getBoundingClientRect();
        return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
      };
      stage.addEventListener("pointerdown", (e) => {
        if (e.target.closest(".zoom-ui")) return;  // the ⤢ expand button, not a crop drag
        if (!S.cur || e.button !== 0) return;
        const p = pos(e), c = curCrop();
        const inside = c && p.x > c.x0 && p.x < c.x1 && p.y > c.y0 && p.y < c.y1;
        drag = inside ? { mode: "move", p0: p, c0: { ...c } } : { mode: "new", p0: p };
        if (!inside) S.crops[S.cur] = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };  // a click without a drag clears the crop
        stage.setPointerCapture(e.pointerId);
        e.preventDefault();
      });
      stage.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const p = pos(e);
        if (drag.mode === "new") {
          S.crops[S.cur] = { x0: Math.min(drag.p0.x, p.x), y0: Math.min(drag.p0.y, p.y), x1: Math.max(drag.p0.x, p.x), y1: Math.max(drag.p0.y, p.y) };
        } else {
          const c = drag.c0, w = c.x1 - c.x0, h = c.y1 - c.y0;
          const x0 = Math.min(1 - w, Math.max(0, c.x0 + p.x - drag.p0.x)), y0 = Math.min(1 - h, Math.max(0, c.y0 + p.y - drag.p0.y));
          S.crops[S.cur] = { x0, y0, x1: x0 + w, y1: y0 + h };
        }
        drawBox();
      });
      const endDrag = () => {
        if (!drag) return;
        const c = curCrop();
        if (drag.mode === "new" && c && (c.x1 - c.x0 < 0.02 || c.y1 - c.y0 < 0.02)) delete S.crops[S.cur];  // a click clears
        drag = null; persist(); drawBox(); schedPreview(); schedCarousel();
      };
      stage.addEventListener("pointerup", endDrag);
      stage.addEventListener("pointercancel", endDrag);

      function openFig(id, keepMode) {
        const f = S.figs[id];
        if (!f) return;
        S.cur = id; persist();
        if (S.mode !== "reframe" && !keepMode) setMode("reframe");
        img.src = f.url;
        decor.set({ caption: f.caption });
        const refs = (f.refs || []).map((r) => `${r.report} › ${r.tab}`);
        figInfo.innerHTML = "";
        figInfo.append(el("b", {}, f.name), ` · ${f.w}×${f.h} · ${f.topic_label}`, el("br"),
          refs.length ? `In: ${[...new Set(refs)].join("; ")}` : "Not embedded in any report", el("br"),
          `Caption from the ${f.caption_from}`);
        drawBox(); renderGallery(); schedPreview();
      }

      function body() {
        return { id: S.cur, crop: curCrop(), decor: decor.value(), card: cardSeg.value() === "card", pad: padSeg.value(), trim: trimBox.checked };
      }
      let seq = 0;
      async function preview() {
        if (!S.cur) return;
        const my = ++seq;
        prevWrap.classList.add("busy");
        try {
          const r = await api.post("/api/figures/preview", { ...body(), mode: "single", width: 560 });
          if (my !== seq) return;
          prevImg.src = r.url;
          if (!prevWrap.contains(prevImg)) { prevWrap.innerHTML = ""; prevWrap.appendChild(prevImg); }
          prevInfo.textContent = `Export will be ${r.out_w}×${r.out_h} px (preview ${r.w}×${r.h}).`;
        } catch (e) { if (my === seq) prevInfo.textContent = e.message; }
        finally { if (my === seq) prevWrap.classList.remove("busy"); }
      }
      const schedPreviewD = debounce(preview, 260);
      function schedPreview(ms) { if (ms === 0) preview(); else schedPreviewD(); }
      async function doExport() {
        if (!S.cur) return ui.toast("Pick a figure first", "bad");
        exportBtn.disabled = true;
        try { await job.run("/api/figures/export", body()); } catch (e) { /* shown in the job box */ }
        finally { exportBtn.disabled = false; }
      }

      // ── carousel ─────────────────────────────────────────────────────────
      const cdecor = ui.decorForm({ width: 1080, aspect: "4:5" }, { aspects: ASPECTS });
      const capLabel = cdecor.el.querySelector("textarea") && cdecor.el.querySelector("textarea").closest("label");
      if (capLabel) capLabel.style.display = "none";  // captions are per slide below
      cdecor.el.addEventListener("input", () => schedCarousel());
      cdecor.el.addEventListener("click", (e) => { if (e.target.closest(".seg button")) schedCarousel(); });
      const cCard = ui.seg([["card", "card"], ["plain", "plain"]], "card", () => schedCarousel());
      const cPad = ui.seg([["tight", "tight"], ["normal", "normal"], ["roomy", "roomy"]], "normal", () => schedCarousel());
      const cTrim = el("input", { type: "checkbox", checked: true, onchange: () => schedCarousel() });
      const cNum = el("input", { type: "checkbox", checked: true, onchange: () => schedCarousel() });
      const sPng = el("input", { type: "checkbox", checked: true });
      const sGif = el("input", { type: "checkbox" });
      const sMp4 = el("input", { type: "checkbox" });
      const sFade = el("input", { type: "checkbox" });
      const sSecs = el("input", { type: "number", min: 1, max: 20, step: 0.5, value: 3, style: { width: "70px" } });
      const slidesEl = el("div", { class: "col" });
      const strip = el("div", { class: "strip" });
      const cInfo = el("div", { class: "hint" });
      const cJob = ui.jobBox();
      const cBtn = el("button", { onclick: () => doCarousel() }, "Export carousel");

      const carouselPane = el("div", { class: "col" },
        el("div", { class: "fig-edit" },
          el("div", { class: "col" },
            el("div", { class: "card col" }, el("h3", {}, "Slides, in order"),
              el("div", { class: "hint" }, "Click figures on the left to add or remove them. A crop made in Reframe applies here too. Each slide's caption starts as its alt text."),
              slidesEl),
            el("div", { class: "card col" }, el("h3", {}, "Shared framing"), cdecor.el,
              el("div", { class: "opts" },
                el("label", { class: "f" }, "Mode", cCard), el("label", { class: "f" }, "Card padding", cPad),
                el("label", { class: "f inline" }, cTrim, "trim"), el("label", { class: "f inline" }, cNum, "number slides 1/N")))),
          el("div", { class: "col" },
            el("div", { class: "card col" }, el("h3", {}, "Preview"), strip, cInfo,
              el("div", { class: "opts" },
                el("label", { class: "f inline" }, sPng, "PNG set"),
                el("label", { class: "f inline" }, sGif, "slideshow GIF"),
                el("label", { class: "f inline" }, sMp4, "slideshow MP4"),
                el("label", { class: "f" }, "seconds per slide", sSecs),
                el("label", { class: "f inline" }, sFade, "crossfade")),
              el("div", { class: "row" }, cBtn)),
            cJob.el)));

      function renderSlides() {
        slidesEl.innerHTML = "";
        S.sel = S.sel.filter((id) => S.figs[id]);
        if (!S.sel.length) { slidesEl.appendChild(el("p", { class: "muted" }, "No slides yet.")); return; }
        S.sel.forEach((id, i) => {
          const f = S.figs[id];
          const cap = el("textarea", { rows: 3 }, S.captions[id] != null ? S.captions[id] : f.caption);
          cap.addEventListener("input", () => { S.captions[id] = cap.value; persist(); schedCarousel(); });
          const move = (d) => { const j = i + d; if (j < 0 || j >= S.sel.length) return; [S.sel[i], S.sel[j]] = [S.sel[j], S.sel[i]]; persist(); renderSlides(); renderGallery(); schedCarousel(); };
          slidesEl.appendChild(el("div", { class: "slide-row" },
            el("div", { class: "n" }, String(i + 1)),
            el("img", { src: f.thumb, alt: f.name, title: f.name }),
            el("div", { class: "col", style: { gap: "4px" } }, el("span", { class: "hint mono" }, f.name + (S.crops[id] ? " · cropped" : "")), cap),
            el("div", { class: "col", style: { gap: "4px" } },
              el("button", { class: "ghost small", title: "up", onclick: () => move(-1) }, "↑"),
              el("button", { class: "ghost small", title: "down", onclick: () => move(1) }, "↓"),
              el("button", { class: "danger small", title: "remove", onclick: () => toggleSel(id) }, "×"))));
        });
      }
      function cbody() {
        const captions = {};
        for (const id of S.sel) captions[id] = S.captions[id] != null ? S.captions[id] : S.figs[id].caption;
        const crops = {};
        for (const id of S.sel) if (S.crops[id]) crops[id] = S.crops[id];
        return { ids: S.sel.slice(), crops, captions, decor: { ...cdecor.value(), caption: "" }, card: cCard.value() === "card",
                 pad: cPad.value(), trim: cTrim.checked, numbers: cNum.checked };
      }
      let cseq = 0;
      async function carouselPreview() {
        if (S.mode !== "carousel") return;
        const my = ++cseq;
        if (!S.sel.length) { strip.innerHTML = ""; cInfo.textContent = "Add figures to preview the set."; return; }
        cInfo.textContent = "rendering…";
        try {
          const r = await api.post("/api/figures/preview", { ...cbody(), mode: "carousel", width: 340 });
          if (my !== cseq) return;
          strip.innerHTML = "";
          r.slides.forEach((s, i) => {
            const im = strip.appendChild(el("img", { src: s.url, alt: "" }));
            if (ui.zoom) ui.zoom.attach(im, () => ({ src: im.src, title: `slide ${i + 1} of ${r.slides.length}`,
              hiSrc: async () => {
                const full = await api.post("/api/figures/preview", { ...cbody(), mode: "carousel",
                  width: Math.max(200, Math.min(2160, +(cdecor.value().width) || 1080)) });
                return full.slides[i].url;
              } }));
          });
          cInfo.textContent = `${r.slides.length} slides, each ${r.out_w}×${r.out_h} px.`;
        } catch (e) { if (my === cseq) cInfo.textContent = e.message; }
      }
      const schedCarousel = debounce(carouselPreview, 450);
      async function doCarousel() {
        if (!S.sel.length) return ui.toast("Add figures to the carousel first", "bad");
        if (!sPng.checked && !sGif.checked && !sMp4.checked) return ui.toast("Choose PNG set, GIF or MP4", "bad");
        cBtn.disabled = true;
        try {
          await cJob.run("/api/figures/carousel", { ...cbody(), png: sPng.checked,
            slideshow: { gif: sGif.checked, mp4: sMp4.checked, seconds: +sSecs.value || 3, fade: sFade.checked } });
        } catch (e) { /* shown in the job box */ }
        finally { cBtn.disabled = false; }
      }

      // ── shell ────────────────────────────────────────────────────────────
      const modeSeg = ui.seg([["reframe", "Reframe"], ["carousel", `Carousel (${S.sel.length})`]], S.mode, (v) => setMode(v));
      const editor = el("div", { class: "col" });
      function setMode(m) {
        S.mode = m; persist(); modeSeg.set(m);
        editor.innerHTML = "";
        editor.appendChild(m === "carousel" ? carouselPane : reframePane);
        renderGallery();
        if (m === "carousel") { renderSlides(); schedCarousel(); } else schedPreview();
      }
      root.append(
        el("div", { class: "row", style: { alignItems: "center", marginBottom: "12px" } },
          el("h2", { style: { margin: 0 } }, "Figures"), modeSeg, el("span", { class: "grow" }),
          el("span", { class: "hint" }, "Report figures and eval contact sheets, reframed for a phone screen"),
          el("button", { class: "ghost small", onclick: () => refresh() }, "refresh")),
        el("div", { class: "fig-layout" }, gallery, editor));

      async function refresh() {
        try {
          const cat = await api.get("/api/figures/catalog");
          S.groups = cat.groups; S.figs = {};
          for (const g of cat.groups) for (const f of g.figures) S.figs[f.id] = f;
        } catch (e) { groupsEl.innerHTML = ""; groupsEl.appendChild(el("p", { class: "bad" }, e.message)); return; }
        renderGallery();
        if (!S.cur || !S.figs[S.cur]) S.cur = S.groups.length && S.groups[0].figures.length ? S.groups[0].figures[0].id : null;
        if (S.cur && !img.getAttribute("src")) openFig(S.cur, true);
        setMode(S.mode);
        if (Studio._goto && Studio._goto.tab === "figures") { const g = Studio._goto; Studio._goto = null; goto(g); }
      }

      // another tab can send us a search: Studio.emit("studio-goto", {tab: "figures", query: "fig_pilot_miss.png"})
      function goto(d) {
        search.value = d.query || "";
        renderGallery();
        const q = (d.query || "").trim().toLowerCase();
        const hits = Object.values(S.figs).filter((f) => matches(f, q));
        if (hits.length === 1) openFig(hits[0].id);
      }
      Studio.on("studio-goto", (d) => { if (d && d.tab === "figures" && Object.keys(S.figs).length) { Studio._goto = null; goto(d); } });
      refresh();
    },
  });
})();
