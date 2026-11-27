// Model & loss: a gallery of explainer graphics (architecture, scale, loss cards, flow-matching toy, training curves).
// The server renders every preview PNG at the export size (debounced on any change); exports run as background jobs.
// Zoom: ctrl/⌘+scroll or pinch zooms the preview in place (Studio.ui.zoomPane); a click or ⤢ opens the full-screen
// viewer, which swaps in the SVG of the same picture (vector: sharp at any zoom). Without the core zoom helpers the
// expand button opens the SVG in a new tab.
(function () {
  const { el, ui, api } = Studio;

  const CSS = `
  .tab-diagrams .dg { display: grid; grid-template-columns: 250px minmax(0, 1fr) 360px; gap: 16px; align-items: start; }
  @media (max-width: 1250px) { .tab-diagrams .dg { grid-template-columns: 220px minmax(0, 1fr); }
    .tab-diagrams .dg-side { grid-column: 1 / -1; } }
  @media (max-width: 800px) { .tab-diagrams .dg { grid-template-columns: 1fr; } }
  .tab-diagrams .dg-list { display: flex; flex-direction: column; gap: 8px; position: sticky; top: 64px; }
  .tab-diagrams .dg-item { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px;
    cursor: pointer; text-align: left; color: var(--fg); font: inherit; font-weight: 400; }
  .tab-diagrams .dg-item:hover { border-color: var(--accent); filter: none; }
  .tab-diagrams .dg-item.on { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); background: var(--panel2); }
  .tab-diagrams .dg-item b { display: block; font-size: 13px; margin-bottom: 3px; }
  .tab-diagrams .dg-item span { font-size: 12px; color: var(--muted); line-height: 1.35; }
  .tab-diagrams .dg-item .pill { margin-left: 6px; vertical-align: 1px; }
  .tab-diagrams .dg-stage { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px; }
  .tab-diagrams .dg-imgbox { position: relative; display: flex; justify-content: center; background: #000; border-radius: 8px;
    min-height: 320px; overflow: hidden; }
  .tab-diagrams .dg-imgbox img { max-width: 100%; max-height: 78vh; display: block; object-fit: contain; transition: opacity .15s; }
  .tab-diagrams .dg-imgbox.zoom-pane { display: block; }
  .tab-diagrams .dg-imgbox.busy img { opacity: .55; }
  .tab-diagrams .dg-busy { position: absolute; top: 10px; right: 12px; font-size: 12px; color: #fff; background: rgba(0,0,0,.6);
    padding: 3px 8px; border-radius: 999px; display: none; }
  .tab-diagrams .dg-imgbox.busy .dg-busy { display: block; }
  .tab-diagrams .dg-bar { display: flex; gap: 10px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
  .tab-diagrams .dg-bar input[type=range] { flex: 1; min-width: 160px; }
  .tab-diagrams .dg-src { margin-top: 8px; }
  .tab-diagrams .dg-src code { font-size: 11px; background: var(--bg); border: 1px solid var(--line); border-radius: 5px;
    padding: 1px 5px; margin: 2px 4px 2px 0; display: inline-block; color: var(--muted); }
  .tab-diagrams .dg-side { display: flex; flex-direction: column; gap: 14px; }
  .tab-diagrams .dg-fmt { display: flex; gap: 14px; flex-wrap: wrap; }
  .tab-diagrams .dg-num { display: flex; gap: 10px; flex-wrap: wrap; }
  .tab-diagrams .dg-num input { width: 80px; }
  .tab-diagrams .dg-err { color: var(--bad); font-size: 12px; white-space: pre-wrap; }
  .tab-diagrams .dg-bar .grow { flex: 1; }
  .tab-diagrams .dg-res { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 8px; }
  `;

  Studio.registerTab({
    id: "diagrams",
    mount(root) {
      root.appendChild(el("style", {}, CSS));
      const listBox = el("div", { class: "dg-list" });
      const img = el("img", { alt: "preview" });
      const imgBox = el("div", { class: "dg-imgbox" }, img, el("div", { class: "dg-busy" }, "rendering…"));
      const info = el("span", { class: "hint" });
      const err = el("div", { class: "dg-err" });
      const srcBox = el("div", { class: "dg-src hint" });
      const frameRow = el("div", { class: "dg-bar" });
      const stageTitle = el("h3", { style: { margin: "0 0 10px" } });
      const stage = el("div", { class: "dg-stage" }, stageTitle, imgBox, frameRow,
        el("div", { class: "dg-bar" }, info), err, srcBox);
      const paramsCard = el("div", { class: "card" });
      const decorCard = el("div", { class: "card" });
      const exportCard = el("div", { class: "card" });
      const side = el("div", { class: "dg-side" }, paramsCard, decorCard, exportCard);
      root.append(el("div", { class: "dg" }, listBox, stage, side));

      let cat = [], cur = null, decorForm = null, frame = null, timer = null, reqId = 0, lastUrl = null;
      let shown = null;  // the preview on screen: {q (its query string), url (PNG object URL), title}
      let onFrame = () => {};  // the export card's frame hint
      const memo = {};  // per visual: {params, decor}
      const job = ui.jobBox();

      // The SVG of exactly the picture on screen (same visual, params, framing and frame).
      const svgUrl = () => (shown ? `/api/diagrams/preview?${shown.q}&format=svg` : null);
      const viewerOpts = () => shown && { src: shown.url, hiSrc: svgUrl, kind: "image", title: shown.title, download: svgUrl() };
      function expand() {
        const o = viewerOpts();
        if (!o) return;
        if (ui.zoom) ui.zoom.open(o);
        else window.open(o.download, "_blank", "noopener");
      }
      let pane = null, clickTimer = null;
      if (ui.zoom && ui.zoomPane) {
        // A click at fit opens the viewer; wait out a double-click (the pane's reset) first. Zoomed in, clicks pan.
        pane = ui.zoomPane(imgBox, img, { maxHeight: "78vh", expand: viewerOpts, onClick: () => {
          if (pane && !pane.zoomer.atFit) return;
          clearTimeout(clickTimer); clickTimer = setTimeout(expand, 260);
        } });
        imgBox.classList.add("zoomable");
        imgBox.addEventListener("dblclick", () => clearTimeout(clickTimer));
        // Zoomed past one PNG pixel per screen pixel, show the SVG of the same picture inline (same size, so the
        // pane keeps its zoom and pan). Dropped if the preview changed while it loaded.
        new MutationObserver(sharpen).observe(img, { attributes: true, attributeFilter: ["style"] });
      }
      let sharpFor = null;  // shown.q whose SVG is (being) swapped in
      function sharpen() {
        if (!pane || !shown || sharpFor === shown.q || !(parseFloat(img.style.width) > img.naturalWidth * 1.05)) return;
        const q = (sharpFor = shown.q), src = svgUrl(), pre = new Image();
        pre.onload = () => {
          if (!shown || shown.q !== q) return;
          img.src = src;
          info.textContent = info.textContent.replace(/( · sharp SVG while zoomed)?$/, " · sharp SVG while zoomed");
        };
        pre.onerror = () => { if (sharpFor === q) sharpFor = null; };
        pre.src = src;
      }
      const expandBtn = el("button", { class: "ghost small", type: "button", title: ui.zoom
        ? "full screen: scroll to zoom, drag to pan; loads the SVG, sharp at any zoom" : "open the SVG in a new tab",
        onclick: expand }, "⤢ expand");
      info.parentNode.append(el("span", { class: "grow" }),
        pane ? el("span", { class: "hint" }, "ctrl/⌘ + scroll or pinch to zoom here") : null, expandBtn);

      function v() { return cat.find((x) => x.id === cur); }
      function stateOf(id) {
        const vis = cat.find((x) => x.id === id);
        if (!memo[id]) {
          const params = {};
          (vis.params || []).forEach((p) => (params[p.key] = p.default));
          memo[id] = { params, decor: Object.assign({}, vis.decor, { aspect: vis.aspect }) };
        }
        return memo[id];
      }

      function schedule(delay) {
        clearTimeout(timer);
        timer = setTimeout(refresh, delay === undefined ? 350 : delay);
      }

      async function refresh() {
        const vis = v();
        if (!vis) return;
        const st = stateOf(cur);
        st.decor = decorForm.value();
        const q = new URLSearchParams({ vis: cur, params: JSON.stringify(st.params), decor: JSON.stringify(st.decor),
                                        frame: frame === null ? "" : String(frame) });
        const shownFrame = frame;  // the frame this request renders
        const my = ++reqId;
        imgBox.classList.add("busy");
        err.textContent = "";
        const t0 = performance.now();
        try {
          const r = await fetch(`/api/diagrams/preview?${q}`);
          if (my !== reqId) return;
          if (!r.ok) {
            let msg = `${r.status} ${r.statusText}`;
            try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
            throw new Error(msg);
          }
          const blob = await r.blob();
          if (my !== reqId) return;
          const url = URL.createObjectURL(blob);
          img.onload = () => {
            img.onload = null;  // once: a later swap to the SVG must not run this again
            info.textContent = `${img.naturalWidth} × ${img.naturalHeight} px · ${ui.fmtBytes(blob.size)} PNG · ` +
              `${Math.round(performance.now() - t0)} ms` + (shownFrame === null ? "" : ` · frame at ${Math.round(shownFrame * 100)}%`);
            if (lastUrl) URL.revokeObjectURL(lastUrl);
            lastUrl = url;
            shown = { q: q.toString(), url, title: (st.decor.title || vis.title) +
              (shownFrame === null ? "" : ` · frame at ${Math.round(shownFrame * 100)}%`) };
            sharpen();  // still zoomed in from before: sharpen the new picture too
          };
          img.src = url;
        } catch (e) {
          if (my === reqId) { err.textContent = `Preview failed: ${e.message}`; }
        } finally {
          if (my === reqId) imgBox.classList.remove("busy");
        }
      }

      function buildList() {
        listBox.innerHTML = "";
        for (const vis of cat) {
          listBox.appendChild(el("button", { class: `dg-item ${vis.id === cur ? "on" : ""}`, type: "button",
            onclick: () => select(vis.id) },
            el("b", {}, vis.title, vis.animated ? el("span", { class: "pill" }, "animated") : null),
            el("span", {}, vis.blurb)));
        }
      }

      function buildFrameRow(vis) {
        frameRow.innerHTML = "";
        if (!vis.animated) { frame = null; return; }
        const slider = el("input", { type: "range", min: 0, max: 1000, value: 550, disabled: frame === null });
        const mode = ui.seg([["still", "final still"], ["frame", "scrub frames"]], frame === null ? "still" : "frame", (m) => {
          frame = m === "still" ? null : +slider.value / 1000;
          slider.disabled = m === "still";
          onFrame();
          schedule(0);
        });
        if (vis.id === "arch_anim") mode.querySelector('[data-v="still"]').textContent = "PNG frame";
        slider.addEventListener("input", () => { frame = +slider.value / 1000; onFrame(); schedule(180); });
        frameRow.append(el("span", { class: "hint" }, "Preview"), mode, slider);
      }

      function buildParams(vis, st) {
        paramsCard.innerHTML = "";
        paramsCard.appendChild(el("h3", {}, vis.title));
        if (!(vis.params || []).length) {
          paramsCard.appendChild(el("div", { class: "hint" }, "No options beyond the framing below."));
          return;
        }
        for (const p of vis.params) {
          const seg = ui.seg(p.options, st.params[p.key], (val) => { st.params[p.key] = val; schedule(0); });
          paramsCard.appendChild(el("label", { class: "f" }, p.label, seg));
        }
        if (vis.id === "loss") {
          paramsCard.appendChild(el("div", { class: "hint" },
            "Each card's equation is written from the code or the notes it cites, not the textbook."));
        }
      }

      function buildDecor(vis, st) {
        decorCard.innerHTML = "";
        decorCard.appendChild(el("h3", {}, "Framing"));
        decorForm = ui.decorForm(Object.assign({ width: 1080 }, st.decor), { aspects: vis.aspects });
        decorCard.appendChild(decorForm.el);
        decorCard.appendChild(el("div", { class: "row", style: { marginTop: "8px" } },
          el("button", { class: "ghost small", type: "button", onclick: () => {
            decorForm.set({ title: vis.decor.title, caption: vis.decor.caption }); schedule(0);
          } }, "reset title + caption")));
        decorForm.el.addEventListener("input", () => schedule(500));
        decorForm.el.addEventListener("change", () => schedule(200));
        decorForm.el.addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") schedule(150); });
      }

      function buildExport(vis) {
        exportCard.innerHTML = "";
        exportCard.appendChild(el("h3", {}, "Export"));
        const box = (k, label, on, enabled) => {
          const c = el("input", { type: "checkbox", checked: on, disabled: !enabled });
          c.dataset.fmt = k;
          return el("label", { class: "f inline" }, c, label);
        };
        const fmts = el("div", { class: "dg-fmt" }, box("png", "PNG", true, true), box("svg", "SVG", false, true),
          box("gif", "GIF", vis.animated, vis.animated), box("mp4", "MP4", vis.animated, vis.animated));
        // PNG resolution: a multiple of the framing width (the whole layout scales, so text stays crisp)
        let pngScale = 1;
        const resHint = el("span", { class: "hint" });
        const syncRes = () => {
          const w = (decorForm && decorForm.value().width) || 1080;
          resHint.textContent = `${Math.min(4320, Math.round(w * pngScale / 2) * 2)} px wide`;
        };
        const res = el("div", { class: "dg-res" }, el("span", { class: "hint" }, "PNG size"),
          ui.seg([[1, "1×"], [2, "2×"], [3, "3×"]], 1, (x) => { pngScale = x; syncRes(); }), resHint);
        syncRes();
        if (decorForm) decorForm.el.addEventListener("input", syncRes);
        // PNG and SVG are one picture: the still, or for an animation the frame shown in the preview
        const frameHint = el("div", { class: "hint", style: { margin: "6px 0 10px" } });
        onFrame = () => {
          if (!vis.animated) { frameHint.textContent = "SVG: vector, text as outlines; for slides, blogs and print. " +
            "Most social sites want the PNG."; return; }
          frameHint.textContent = frame === null
            ? `PNG / SVG: ${vis.id === "arch_anim" ? "the default frame" : "the final still"}. Scrub frames in the ` +
              "preview to export another frame."
            : `PNG / SVG: the frame at ${Math.round(frame * 100)}%, as in the preview.`;
        };
        onFrame();
        const fps = el("input", { type: "number", min: 6, max: 30, step: 1, value: vis.fps || 20 });
        const gw = el("input", { type: "number", min: 320, max: 2160, step: 40, value: 720 });
        const mb = el("input", { type: "number", min: 1, max: 30, step: 1, value: 8 });
        const nums = el("div", { class: "dg-num" },
          el("label", { class: "f" }, "fps", fps), el("label", { class: "f" }, "GIF width", gw),
          el("label", { class: "f" }, "GIF max MB", mb));
        if (!vis.animated) nums.style.display = "none";
        const go = el("button", { type: "button", onclick: async () => {
          const formats = [...fmts.querySelectorAll("input:checked")].map((c) => c.dataset.fmt);
          if (!formats.length) { ui.toast("Pick at least one format", "bad"); return; }
          const st = stateOf(cur);
          st.decor = decorForm.value();
          go.disabled = true;
          try {
            await job.run("/api/diagrams/export", { vis: cur, params: st.params, decor: st.decor, formats,
              frame: vis.animated ? frame : null, png_scale: pngScale,
              fps: +fps.value, gif_width: +gw.value, max_mb: +mb.value });
          } catch (e) { /* jobBox shows it */ } finally { go.disabled = false; }
        } }, "Export");
        exportCard.append(fmts, res, frameHint, nums,
          vis.animated ? el("div", { class: "hint" }, "MP4 renders every frame at full size; the GIF is scaled to its width " +
            "and shrunk further if it is over the MB cap.") : "",
          el("div", { class: "row", style: { marginTop: "10px", alignItems: "center" } }, go,
            el("span", { class: "hint" }, "Exports go to the Library tab.")),
          job.el);
      }

      function select(id) {
        if (cur && decorForm) stateOf(cur).decor = decorForm.value();
        cur = id;
        shown = null;
        const vis = v();
        const st = stateOf(id);
        frame = null;
        stageTitle.textContent = vis.title;
        srcBox.innerHTML = "";
        srcBox.append("Sources: ", ...vis.sources.map((s) => el("code", {}, s)));
        buildList(); buildFrameRow(vis); buildParams(vis, st); buildDecor(vis, st); buildExport(vis);
        try { localStorage.setItem("diagrams.cur", id); } catch (e) { /* storage blocked */ }
        schedule(0);
      }

      api.get("/api/diagrams/catalog").then((res) => {
        cat = res.visuals;
        let first = cat[0].id;
        try { const s = localStorage.getItem("diagrams.cur"); if (s && cat.some((x) => x.id === s)) first = s; } catch (e) { /* */ }
        select(first);
      }).catch((e) => { root.appendChild(el("div", { class: "card bad" }, `Could not load the catalog: ${e.message}`)); });
      Studio.on("settings-changed", () => schedule(0));
    },
  });
})();
