// Library: every export so far, filterable by kind and tab, with download / copy path / copy text / delete.
(function () {
  const { el, ui, api } = Studio;
  Studio.registerTab({
    id: "library",
    mount(root) {
      let kind = "all";
      const grid = el("div", { class: "grid", style: { gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))" } });
      const info = el("div", { class: "hint" });
      const seg = ui.seg([["all", "all"], ["gif", "GIF"], ["mp4", "MP4"], ["png", "PNG"], ["svg", "SVG"]], kind, (v) => { kind = v; load(); });
      root.append(el("div", { class: "row", style: { alignItems: "center", marginBottom: "14px" } },
        el("h2", { style: { margin: 0 } }, "Library"), seg, el("span", { class: "grow" }), info,
        el("button", { class: "ghost small", onclick: load }, "refresh")), grid);
      async function load() {
        const { exports, dir } = await api.get("/api/exports");
        const shown = exports.filter((r) => kind === "all" || r.kind === kind);
        const total = shown.reduce((s, r) => s + r.bytes, 0);
        info.textContent = `${shown.length} export(s), ${ui.fmtBytes(total)} in ${dir}`;
        grid.innerHTML = "";
        if (!shown.length) grid.appendChild(el("p", { class: "muted" }, "Nothing exported yet. Make something in the other tabs."));
        for (const r of shown) {
          const card = ui.exportCard(r);
          const src = r.meta && (r.meta.tab || r.meta.source);
          card.querySelector(".meta").append(
            src ? el("span", { class: "pill" }, r.meta.tab || "") : null,
            el("button", { class: "danger small", onclick: async () => {
              if (!confirm(`Delete ${r.id}?`)) return;
              await api.post("/api/exports/delete", { id: r.id }); load();
            } }, "delete"));
          grid.appendChild(card);
        }
      }
      this._load = load;
      Studio.on("exports-changed", () => load());
      load();
    },
    onShow() { this._load && this._load(); },
  });
})();
