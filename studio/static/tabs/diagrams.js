// Model & loss: a gallery of explainer graphics (architecture, scale, loss cards, flow-matching toy, training curves).
// The server renders every preview PNG at the export size (debounced on any change); exports run as background jobs.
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
      const memo = {};  // per visual: {params, decor}
      const job = ui.jobBox();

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
            info.textContent = `${img.naturalWidth} × ${img.naturalHeight} px · ${ui.fmtBytes(blob.size)} PNG · ` +
              `${Math.round(performance.now() - t0)} ms` + (frame === null ? "" : ` · frame at ${Math.round(frame * 100)}%`);
            if (lastUrl) URL.revokeObjectURL(lastUrl);
            lastUrl = url;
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
          schedule(0);
        });
        if (vis.id === "arch_anim") mode.querySelector('[data-v="still"]').textContent = "PNG frame";
        slider.addEventListener("input", () => { frame = +slider.value / 1000; schedule(180); });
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
        const fmts = el("div", { class: "dg-fmt" }, box("png", "PNG", true, true),
          box("gif", "GIF", vis.animated, vis.animated), box("mp4", "MP4", vis.animated, vis.animated));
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
              fps: +fps.value, gif_width: +gw.value, max_mb: +mb.value });
          } catch (e) { /* jobBox shows it */ } finally { go.disabled = false; }
        } }, "Export");
        exportCard.append(fmts, nums,
          vis.animated ? el("div", { class: "hint" }, "MP4 renders every frame at full size; the GIF is scaled to its width " +
            "and shrunk further if it is over the MB cap.") : null,
          el("div", { class: "row", style: { marginTop: "10px", alignItems: "center" } }, go,
            el("span", { class: "hint" }, "Exports go to the Library tab.")),
          job.el);
      }

      function select(id) {
        if (cur && decorForm) stateOf(cur).decor = decorForm.value();
        cur = id;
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
