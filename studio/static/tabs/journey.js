// Journey: milestone timeline + stat cards. Edit the story on the left, preview on the right, export PNG / GIF / MP4.
(function () {
  const { el, ui, api } = Studio;
  const css = `
  .tab-journey .ms { display: grid; grid-template-columns: 80px 1fr auto; gap: 6px; align-items: start;
    padding: 8px; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
  .tab-journey .ms textarea { min-height: 40px; }
  .tab-journey .ms .btns { display: flex; flex-direction: column; gap: 4px; }
  .tab-journey .st { display: grid; grid-template-columns: 70px 90px 1fr auto; gap: 6px; align-items: center; }
  .tab-journey .jr-pane { border: 1px solid var(--line); background: var(--bg); }
  `;
  document.head.appendChild(el("style", {}, css));

  Studio.registerTab({
    id: "journey",
    async mount(root) {
      let data = await api.get("/api/journey/data");
      let kind = "timeline";
      const titleIn = el("input", { type: "text", value: data.title || "" });
      const msBox = el("div", { class: "col" }), stBox = el("div", { class: "col" });
      const decor = ui.decorForm({ aspect: "4:5", width: 1080 });
      const img = el("img", { alt: "preview" });
      const imgPane = el("div", { class: "jr-pane" }, img);
      const status = el("span", { class: "hint" });
      const jobs = ui.jobBox();
      const maxMb = el("input", { type: "number", value: 5, min: 1, max: 15, step: 1, style: { width: "70px" } });
      const saveHint = el("span", { class: "hint" });

      const kindSeg = ui.seg([["timeline", "timeline"], ["stats", "stat cards"]], kind, (v) => {
        kind = v; decor.set({ aspect: v === "timeline" ? "4:5" : "1:1" });
        msCard.style.display = v === "timeline" ? "" : "none"; stCard.style.display = v === "stats" ? "" : "none";
        schedule();
      });

      function msRow(m, i) {
        const date = el("input", { type: "text", value: m.date, oninput: (e) => { m.date = e.target.value; changed(); } });
        const title = el("input", { type: "text", value: m.title, oninput: (e) => { m.title = e.target.value; changed(); } });
        const detail = el("textarea", { rows: 2, oninput: (e) => { m.detail = e.target.value; changed(); } }, m.detail);
        const key = el("input", { type: "checkbox", checked: !!m.key, onchange: (e) => { m.key = e.target.checked; changed(); } });
        const move = (d) => { const a = data.milestones; const j = i + d; if (j < 0 || j >= a.length) return; [a[i], a[j]] = [a[j], a[i]]; renderLists(); changed(); };
        return el("div", { class: "ms" }, date, el("div", { class: "col", style: { gap: "4px" } }, title, detail,
          el("label", { class: "f inline" }, key, "highlight")),
          el("div", { class: "btns" }, el("button", { class: "ghost small", onclick: () => move(-1) }, "↑"),
            el("button", { class: "ghost small", onclick: () => move(1) }, "↓"),
            el("button", { class: "danger small", onclick: () => { data.milestones.splice(i, 1); renderLists(); changed(); } }, "×")));
      }
      function stRow(s, i) {
        const inp = (k, ph) => el("input", { type: "text", value: s[k] || "", placeholder: ph, oninput: (e) => { s[k] = e.target.value; changed(); } });
        return el("div", { class: "st" }, inp("from", "from"), inp("value", "value"), inp("label", "label"),
          el("button", { class: "danger small", onclick: () => { data.stats.splice(i, 1); renderLists(); changed(); } }, "×"));
      }
      function renderLists() {
        msBox.innerHTML = ""; data.milestones.forEach((m, i) => msBox.appendChild(msRow(m, i)));
        stBox.innerHTML = ""; data.stats.forEach((s, i) => stBox.appendChild(stRow(s, i)));
      }
      titleIn.oninput = () => { data.title = titleIn.value; changed(); };

      let saveT = null, prevT = null;
      function changed() {
        saveHint.textContent = "unsaved…";
        clearTimeout(saveT);
        saveT = setTimeout(async () => { data = Object.assign(data, await api.post("/api/journey/data", data)); saveHint.textContent = "saved"; }, 700);
        schedule();
      }
      function body() {
        const d = decor.value();
        if (kind === "timeline" && !d.title) d.title = data.title;
        return { kind, data, decor: d };
      }
      function schedule() { clearTimeout(prevT); prevT = setTimeout(preview, 350); }
      async function preview() {
        status.textContent = "rendering preview…";
        try {
          const r = await fetch("/api/journey/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body()) });
          if (!r.ok) throw new Error((await r.json()).error);
          const url = URL.createObjectURL(await r.blob());
          if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
          img.src = url; status.textContent = "";
        } catch (e) { status.textContent = e.message; }
      }
      // zoom: ctrl/⌘+scroll or the overlay buttons in place; click or ⤢ opens the full-screen viewer, which swaps in
      // the export-size render (the live preview is capped at 720 px)
      const fullRes = async () => {
        const r = await fetch("/api/journey/preview", { method: "POST", headers: { "Content-Type": "application/json" },
                                                        body: JSON.stringify(Object.assign(body(), { full: true })) });
        if (!r.ok) throw new Error("full-size render failed");
        return URL.createObjectURL(await r.blob());
      };
      const viewer = () => ({ src: img.src, hiSrc: fullRes, title: kind === "timeline" ? "Journey: timeline" : "Journey: stat cards" });
      if (ui.zoomPane) ui.zoomPane(imgPane, img, { maxHeight: "80vh", expand: viewer, onClick: () => ui.zoom.open(viewer()) });
      decor.el.addEventListener("input", schedule);
      decor.el.addEventListener("click", schedule);

      const exportBtn = (fmt, label) => el("button", { class: fmt === "png" ? "" : "ghost", onclick: () =>
        jobs.run("/api/journey/render", Object.assign(body(), { format: fmt, max_mb: fmt === "gif" ? +maxMb.value : null })).catch(() => {}) }, label);

      const msCard = el("div", { class: "card col" }, el("h3", {}, "Milestones"), el("label", { class: "f" }, "Timeline title", titleIn), msBox,
        el("button", { class: "ghost small", onclick: () => { data.milestones.push({ date: "", title: "New milestone", detail: "", key: false }); renderLists(); changed(); } }, "+ milestone"));
      const stCard = el("div", { class: "card col", style: { display: "none" } }, el("h3", {}, "Stat cards"),
        el("div", { class: "hint" }, "value counts up in the animation; 'from' shows as from → value"), stBox,
        el("button", { class: "ghost small", onclick: () => { data.stats.push({ value: "0", from: "", label: "" }); renderLists(); changed(); } }, "+ stat"));

      root.append(el("div", { class: "row", style: { alignItems: "center", marginBottom: "12px" } },
        el("h2", { style: { margin: 0 } }, "Journey"), kindSeg, saveHint,
        el("span", { class: "hint" }, "The story so far, as a timeline or big numbers. Numbers come from the notebook; edit freely.")),
        el("div", { class: "split", style: { gridTemplateColumns: "minmax(0, 1fr) minmax(380px, 520px)" } },
          el("div", { class: "col" }, msCard, stCard),
          el("div", { class: "col sticky" },
            el("div", { class: "card col preview" }, el("div", { class: "row", style: { justifyContent: "space-between" } }, el("h3", {}, "Preview"), status), imgPane,
              el("div", { class: "hint" }, "Click to expand · ctrl/⌘ + scroll or pinch to zoom here")),
            el("div", { class: "card col" }, el("h3", {}, "Framing"), decor.el),
            el("div", { class: "card col" }, el("h3", {}, "Export"),
              el("div", { class: "row", style: { alignItems: "center" } }, exportBtn("png", "PNG"), exportBtn("gif", "animated GIF"), exportBtn("mp4", "MP4"),
                el("label", { class: "f inline" }, "GIF ≤", maxMb, "MB")),
              el("div", { class: "hint" }, "Animated: milestones appear one by one / numbers count up, then a 2.5 s hold."),
              jobs.el))));
      renderLists();
      preview();
    },
  });
})();
