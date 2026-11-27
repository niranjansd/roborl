// Posts: draft social posts. List (status filter, search) on the left, editor on the right: live per-platform counters,
// thread splitting (≤ 280 incl. " i/n", sentence boundaries), media from the Library, copy / mark posted / duplicate /
// delete / new. Edits autosave to ~/data/learnrl/studio/posts.json through /api/posts/save.
(function () {
  "use strict";
  const { el, ui, api } = Studio;

  const CSS = `
  .tab-posts .posts-layout { display: grid; grid-template-columns: 360px minmax(0, 1fr); gap: 16px; align-items: start; }
  @media (max-width: 1000px) { .tab-posts .posts-layout { grid-template-columns: 1fr; } }
  .tab-posts .plist { display: flex; flex-direction: column; gap: 6px; position: sticky; top: 64px; max-height: calc(100vh - 84px); overflow: auto; padding-right: 4px; }
  .tab-posts .pitem { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; cursor: pointer; display: flex; flex-direction: column; gap: 4px; }
  .tab-posts .pitem:hover { border-color: var(--accent); }
  .tab-posts .pitem.cur { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .tab-posts .pitem .tt { font-weight: 600; font-size: 13px; }
  .tab-posts .pitem .ex { color: var(--muted); font-size: 12px; line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .tab-posts .pitem .mt { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; font-size: 11px; color: var(--muted); }
  .tab-posts .pill.posted { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 40%, transparent); }
  .tab-posts .pill.thread { color: var(--accent2); } .tab-posts .pill.long { color: var(--warn); }
  .tab-posts .ptext { min-height: 260px; font-size: 14px; line-height: 1.55; }
  .tab-posts .counters { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab-posts .counter { background: var(--bg); border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px; font-size: 12px; color: var(--muted); }
  .tab-posts .counter b { color: var(--fg); font-weight: 600; }
  .tab-posts .counter.over { border-color: var(--bad); color: var(--bad); } .tab-posts .counter.over b { color: var(--bad); }
  .tab-posts .counter .bar { display: inline-block; width: 46px; height: 4px; border-radius: 2px; background: var(--line); margin-left: 6px; vertical-align: middle; overflow: hidden; }
  .tab-posts .counter .bar i { display: block; height: 100%; background: var(--accent); }
  .tab-posts .counter.over .bar i { background: var(--bad); }
  .tab-posts .chunk { display: grid; grid-template-columns: 34px minmax(0, 1fr) auto; gap: 10px; align-items: start; background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 9px 10px; }
  .tab-posts .chunk .i { color: var(--accent); font-weight: 700; font-size: 13px; }
  .tab-posts .chunk .tx { white-space: pre-wrap; font-size: 13px; line-height: 1.5; word-break: break-word; }
  .tab-posts .chunk .side { display: flex; flex-direction: column; gap: 6px; align-items: flex-end; }
  .tab-posts .media-grid { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab-posts .mthumb { width: 150px; background: var(--bg); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; font-size: 11px; position: relative; }
  .tab-posts .mthumb img, .tab-posts .mthumb video { width: 100%; height: 96px; object-fit: contain; background: #000; display: block; }
  .tab-posts .mthumb .cap { padding: 4px 6px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tab-posts .mthumb .x { position: absolute; top: 4px; right: 4px; padding: 0 7px; border-radius: 999px; }
  .tab-posts .mthumb.missing { display: flex; align-items: center; justify-content: center; height: 120px; color: var(--bad); text-align: center; padding: 6px; }
  .tab-posts .saved { font-size: 12px; color: var(--muted); }
  .tab-posts .saved.dirty { color: var(--warn); }
  .tab-posts .src { font-family: "DejaVu Sans Mono", ui-monospace, monospace; font-size: 12px; min-height: 70px; }
  `;

  // ── counting (mirrors studio/posts_text.py) ────────────────────────────────
  const LIMITS = [["x", "X", 280], ["bluesky", "Bluesky", 300], ["threads", "Threads", 500], ["linkedin", "LinkedIn", 3000]];
  const URL_RE = /https?:\/\/\S+|www\.\S+/g;
  const light = (cp) => (cp <= 4351) || (cp >= 8192 && cp <= 8205) || (cp >= 8208 && cp <= 8223) || (cp >= 8242 && cp <= 8247);
  function xPlain(s) {
    let n = 0, afterZwj = false;
    for (const ch of s) {
      const cp = ch.codePointAt(0);
      if (cp === 0x200d || cp === 0xfe0e || cp === 0xfe0f || (cp >= 0x1f3fb && cp <= 0x1f3ff)) { afterZwj = cp === 0x200d; continue; }
      if (afterZwj && !light(cp)) { afterZwj = false; continue; }
      afterZwj = false;
      n += light(cp) ? 1 : 2;
    }
    return n;
  }
  function xLen(text) {
    let n = 0, pos = 0;
    for (const m of text.matchAll(URL_RE)) { n += xPlain(text.slice(pos, m.index)) + 23; pos = m.index + m[0].length; }
    return n + xPlain(text.slice(pos));
  }
  const seg = typeof Intl !== "undefined" && Intl.Segmenter ? new Intl.Segmenter(undefined, { granularity: "grapheme" }) : null;
  const graphemes = (t) => (seg ? [...seg.segment(t)].length : [...t].length);
  const counts = (t) => ({ x: xLen(t), bluesky: graphemes(t), threads: [...t].length, linkedin: [...t].length });
  const stripBreaks = (t) => t.replace(/^\s*-{3,}\s*$/gm, "").replace(/\n{3,}/g, "\n\n").trim();
  const debounce = (fn, ms) => { let t; const f = (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; f.flush = (...a) => { clearTimeout(t); return fn(...a); }; return f; };

  Studio.registerTab({
    id: "posts",
    mount(root) {
      root.appendChild(el("style", {}, CSS));
      const S = { posts: [], cur: null, filter: "draft", q: "", dirty: false, exports: [] };

      // ── list ─────────────────────────────────────────────────────────────
      const filterSeg = ui.seg([["all", "all"], ["draft", "drafts"], ["posted", "posted"]], S.filter, (v) => { S.filter = v; renderList(); });
      const search = el("input", { type: "search", placeholder: "Search posts…", style: { width: "200px" } });
      search.addEventListener("input", () => { S.q = search.value.trim().toLowerCase(); renderList(); });
      const info = el("span", { class: "hint" });
      const listEl = el("div", { class: "plist" });
      const editor = el("div", { class: "col" });

      root.append(
        el("div", { class: "row", style: { alignItems: "center", marginBottom: "12px" } },
          el("h2", { style: { margin: 0 } }, "Posts"), filterSeg, search, el("span", { class: "grow" }), info,
          el("button", { class: "ghost small", title: "Add back any seed draft you deleted", onclick: reseed }, "restore seed drafts"),
          el("button", { onclick: () => create("single") }, "New post")),
        el("div", { class: "posts-layout" }, listEl, editor));

      function visible() {
        return S.posts.filter((p) => (S.filter === "all" || p.status === S.filter) &&
          (!S.q || `${p.title} ${p.text} ${p.suggested_visual}`.toLowerCase().includes(S.q)));
      }
      function renderList() {
        const vis = visible();
        listEl.innerHTML = "";
        const nd = S.posts.filter((p) => p.status === "draft").length;
        info.textContent = `${nd} draft${nd === 1 ? "" : "s"}, ${S.posts.length - nd} posted`;
        if (!vis.length) listEl.appendChild(el("p", { class: "muted" }, S.posts.length ? "Nothing matches." : "No posts yet."));
        for (const p of vis) {
          const n = p.kind === "long" ? [...p.text].length : xLen(p.text);
          const lim = p.kind === "long" ? 3000 : 280, lab = p.kind === "long" ? "LinkedIn" : "X";
          listEl.appendChild(el("div", { class: `pitem ${S.cur && S.cur.id === p.id ? "cur" : ""}`, onclick: () => open(p.id) },
            el("div", { class: "tt" }, p.title || "(untitled)"),
            el("div", { class: "ex" }, stripBreaks(p.text).slice(0, 180)),
            el("div", { class: "mt" },
              el("span", { class: `pill ${p.status}` }, p.status === "posted" ? `posted ${p.posted_on || ""}` : "draft"),
              el("span", { class: `pill ${p.kind}` }, p.kind),
              p.kind !== "thread" ? el("span", { class: n > lim ? "bad" : "" }, `${lab} ${n}/${lim}`) : null,
              p.media && p.media.length ? el("span", {}, `${p.media.length} media`) : null)));
        }
      }

      // ── editor ───────────────────────────────────────────────────────────
      const title = el("input", { type: "text", placeholder: "Title (for you; not posted)", style: { flex: "1", minWidth: "200px", fontWeight: "600" } });
      const kindSeg = ui.seg([["single", "single"], ["thread", "thread"], ["long", "long"]], "single", () => { changed(); renderCounters(); renderChunksAuto(); });
      const text = el("textarea", { class: "ptext", placeholder: "Write the post. In a thread, a line with --- forces a new post." });
      const countersEl = el("div", { class: "counters" });
      const savedEl = el("span", { class: "saved" });
      const visual = el("input", { type: "text", placeholder: "Suggested visual, e.g. Figures: fig_pilot_miss.png, card mode, 4:5", style: { flex: "1" } });
      const sources = el("textarea", { class: "src", rows: 3, placeholder: "One notebook file per line" });
      const metaEl = el("div", { class: "hint" });
      const chunksEl = el("div", { class: "col" });
      const chunkHead = el("div", { class: "row", style: { alignItems: "center", justifyContent: "space-between" } });
      const chunkCard = el("div", { class: "card col", style: { display: "none" } }, chunkHead, chunksEl);
      const mediaEl = el("div", { class: "media-grid" });
      const postedBtn = el("button", { class: "ghost", onclick: () => toggleStatus() }, "Mark posted");
      const openVisualBtn = el("button", { class: "ghost small", onclick: () => openVisual() }, "open tab");

      for (const inp of [title, text, visual, sources]) inp.addEventListener("input", () => changed());
      text.addEventListener("input", () => { renderCounters(); renderChunksAuto(); });

      const form = el("div", { class: "col" },
        el("div", { class: "card col" },
          el("div", { class: "row", style: { alignItems: "center" } }, title, kindSeg),
          text, countersEl,
          el("div", { class: "row", style: { alignItems: "center" } },
            el("button", { onclick: () => copyText() }, "Copy text"),
            el("button", { class: "ghost", onclick: () => renderChunks(true) }, "Split into thread"),
            postedBtn,
            el("button", { class: "ghost", onclick: () => dup() }, "Duplicate"),
            el("button", { class: "danger", onclick: () => del() }, "Delete"),
            el("span", { class: "grow" }), savedEl)),
        chunkCard,
        el("div", { class: "card col" },
          el("div", { class: "row", style: { alignItems: "center", justifyContent: "space-between" } },
            el("h3", { style: { margin: 0 } }, "Media"),
            el("button", { class: "ghost small", onclick: () => picker() }, "Attach from Library")),
          mediaEl),
        el("div", { class: "card col" },
          el("label", { class: "f" }, "Suggested visual (what to make in the studio)",
            el("div", { class: "row", style: { alignItems: "center", gap: "8px" } }, visual, openVisualBtn)),
          el("label", { class: "f" }, "Sources: the notebook files the facts come from", sources),
          metaEl));

      // For a thread, each platform's counter shows the longest post of the split (the whole text is never posted).
      let lastChunks = null;
      function renderCounters() {
        const thread = kindSeg.value() === "thread" && lastChunks && lastChunks.length;
        const texts = thread ? lastChunks : [text.value];
        const c = { x: 0, bluesky: 0, threads: 0, linkedin: 0 };
        for (const t of texts) { const k = counts(t); for (const key in c) c[key] = Math.max(c[key], k[key]); }
        countersEl.innerHTML = "";
        if (thread) countersEl.appendChild(el("span", { class: "hint", style: { alignSelf: "center" } }, `longest of ${texts.length} posts:`));
        for (const [k, label, lim] of LIMITS) {
          const n = c[k], over = n > lim;
          countersEl.appendChild(el("span", { class: `counter ${over ? "over" : ""}`, title: `${label}: ${n} of ${lim}` },
            `${label} `, el("b", {}, String(n)), `/${lim}`,
            el("span", { class: "bar" }, el("i", { style: { width: `${Math.min(100, (100 * n) / lim)}%` } }))));
        }
      }

      let chunkSeq = 0;
      async function renderChunks(force) {
        const t = text.value;
        if (!t.trim()) { chunkCard.style.display = "none"; return; }
        const my = ++chunkSeq;
        try {
          const r = await api.post("/api/posts/split", { text: t, limit: 280 });
          if (my !== chunkSeq) return;
          chunkCard.style.display = "";
          chunksEl.innerHTML = "";
          chunkHead.innerHTML = "";
          const all = r.chunks.map((c) => c.text);
          lastChunks = all; renderCounters();
          chunkHead.append(
            el("h3", { style: { margin: 0 } }, r.single ? "Fits in one post" : `Thread: ${r.chunks.length} posts, each ≤ ${r.limit} incl. " i/n"`),
            el("div", { class: "row", style: { gap: "6px" } },
              el("button", { class: "ghost small", onclick: () => ui.copy(all.join("\n\n"), "thread") }, "copy all"),
              el("button", { class: "ghost small", onclick: () => (chunkCard.style.display = "none") }, "hide")));
          r.chunks.forEach((c, i) => chunksEl.appendChild(el("div", { class: "chunk" },
            el("div", { class: "i" }, `${i + 1}`),
            el("div", { class: "tx" }, c.text),
            el("div", { class: "side" },
              el("button", { class: "small", onclick: () => ui.copy(c.text, `post ${i + 1}`) }, "copy"),
              el("span", { class: `charcount ${c.x > r.limit ? "over" : ""}` }, `${c.x}/${r.limit}`)))));
        } catch (e) { ui.toast(e.message, "bad"); }
        if (force) chunkCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      const renderChunksD = debounce(() => renderChunks(false), 400);
      function renderChunksAuto() { if (kindSeg.value() === "thread") renderChunksD(); }

      function renderMedia() {
        mediaEl.innerHTML = "";
        const ids = (S.cur && S.cur.media) || [];
        if (!ids.length) { mediaEl.appendChild(el("span", { class: "hint" }, "Nothing attached. Make it in another tab, then attach it from the Library.")); return; }
        const byId = Object.fromEntries(S.exports.map((r) => [r.id, r]));
        ids.forEach((id) => {
          const r = byId[id];
          const rm = el("button", { class: "danger small x", title: "detach", onclick: () => { S.cur.media = S.cur.media.filter((m) => m !== id); changed(); renderMedia(); } }, "×");
          if (!r) { mediaEl.appendChild(el("div", { class: "mthumb missing", title: id }, `missing export: ${id}`, rm)); return; }
          const m = r.kind === "mp4" ? el("video", { src: r.url + "#t=0.5", muted: true, loop: true, autoplay: true, playsinline: true }) : el("img", { src: r.url, alt: r.id, loading: "lazy" });
          // click a thumbnail (image or video, both muted previews here) to see it full screen
          if (ui.zoom) ui.zoom.attach(m, { src: r.url, kind: r.kind === "mp4" ? "video" : "image", title: r.id, download: r.url + "?download=1" });
          mediaEl.appendChild(el("div", { class: "mthumb", title: r.file }, m, el("div", { class: "cap" }, `${r.kind.toUpperCase()} ${r.w}×${r.h} · ${ui.fmtBytes(r.bytes)}`), rm));
        });
      }

      async function loadExports() {
        try { S.exports = (await api.get("/api/exports")).exports || []; } catch (e) { S.exports = []; }
      }
      async function picker() {
        if (!S.cur) return;
        await loadExports();
        const chosen = new Set(S.cur.media || []);
        let kind = "all";
        const grid = el("div", { style: { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))", gap: "10px", maxHeight: "62vh", overflow: "auto" } });
        const draw = () => {
          grid.innerHTML = "";
          const shown = S.exports.filter((r) => kind === "all" || r.kind === kind);
          if (!shown.length) grid.appendChild(el("p", { class: "muted" }, "No exports yet."));
          for (const r of shown) {
            const on = chosen.has(r.id);
            const m = r.kind === "mp4" ? el("video", { src: r.url + "#t=0.5", muted: true, preload: "metadata", style: { width: "100%", height: "110px", objectFit: "contain", background: "#000", display: "block" } })
              : el("img", { src: r.url, loading: "lazy", style: { width: "100%", height: "110px", objectFit: "contain", background: "#000", display: "block" } });
            grid.appendChild(el("div", { title: r.file, style: { border: `2px solid ${on ? "var(--accent)" : "var(--line)"}`, borderRadius: "8px", overflow: "hidden", cursor: "pointer", background: "var(--panel)" },
              onclick: () => { on ? chosen.delete(r.id) : chosen.add(r.id); draw(); } },
              m, el("div", { style: { padding: "5px 7px", fontSize: "11px", display: "flex", gap: "6px", justifyContent: "space-between" } },
                el("span", { class: "pill" }, r.kind.toUpperCase()), el("span", { class: "muted" }, `${r.w}×${r.h}`),
                el("span", { style: { color: on ? "var(--accent)" : "var(--muted)", fontWeight: 700 } }, on ? "✓" : "")),
              el("div", { class: "mono", style: { padding: "0 7px 6px", fontSize: "10px", color: "var(--muted)", wordBreak: "break-all" } }, r.id)));
          }
        };
        const content = el("div", { class: "col" },
          el("div", { class: "row", style: { alignItems: "center" } },
            ui.seg([["all", "all"], ["png", "PNG"], ["gif", "GIF"], ["mp4", "MP4"]], kind, (v) => { kind = v; draw(); }),
            el("span", { class: "grow" }),
            el("button", { onclick: () => {
              const keep = (S.cur.media || []).filter((id) => chosen.has(id));  // existing order first, then new picks
              const add = S.exports.map((r) => r.id).filter((id) => chosen.has(id) && !keep.includes(id));
              S.cur.media = keep.concat(add); changed(); renderMedia(); m.close();
            } }, "Attach selected")),
          grid);
        const m = ui.modal("Attach from the Library", content);
        const box = content.closest(".modal");
        if (box) box.style.width = "min(980px, 94vw)";
        draw();
      }

      // ── state ────────────────────────────────────────────────────────────
      function fill(p) {
        title.value = p.title || ""; kindSeg.set(p.kind || "single"); text.value = p.text || "";
        visual.value = p.suggested_visual || ""; sources.value = (p.source || []).join("\n");
        postedBtn.textContent = p.status === "posted" ? "Mark as draft" : "Mark posted";
        metaEl.textContent = `id ${p.id} · created ${p.created || "?"} · updated ${p.updated || "?"}` + (p.status === "posted" ? ` · posted on ${p.posted_on}` : "");
        savedEl.textContent = ""; savedEl.className = "saved";
        lastChunks = null; renderCounters(); renderMedia();
        chunkCard.style.display = "none";
        if (p.kind === "thread") renderChunks(false);
      }
      function collect() {
        return { ...S.cur, title: title.value, kind: kindSeg.value(), text: text.value, suggested_visual: visual.value,
                 source: sources.value.split("\n").map((s) => s.trim()).filter(Boolean) };
      }
      function changed() {
        if (!S.cur) return;
        S.dirty = true; savedEl.textContent = "unsaved…"; savedEl.className = "saved dirty";
        saveD();
      }
      async function save() {
        if (!S.cur || !S.dirty) return;
        S.dirty = false;
        const body = collect();
        try {
          const p = await api.post("/api/posts/save", { post: body });
          const i = S.posts.findIndex((x) => x.id === p.id);
          if (i >= 0) S.posts[i] = p; else S.posts.unshift(p);
          if (S.cur && S.cur.id === p.id) {
            S.cur = { ...p, media: S.cur.media };
            savedEl.textContent = `saved ${p.updated.slice(11, 16)}`; savedEl.className = "saved";
            metaEl.textContent = `id ${p.id} · created ${p.created} · updated ${p.updated}` + (p.status === "posted" ? ` · posted on ${p.posted_on}` : "");
          }
          renderList();
        } catch (e) { S.dirty = true; savedEl.textContent = `not saved: ${e.message}`; savedEl.className = "saved dirty"; ui.toast(e.message, "bad"); }
      }
      const saveD = debounce(save, 700);

      async function open(id) {
        if (S.dirty) await saveD.flush();
        const p = S.posts.find((x) => x.id === id);
        if (!p) return;
        S.cur = JSON.parse(JSON.stringify(p));
        if (!editor.contains(form)) { editor.innerHTML = ""; editor.appendChild(form); }
        fill(S.cur); renderList();
      }
      async function load(selectId) {
        try {
          const r = await api.get("/api/posts/list");
          S.posts = r.posts || [];
        } catch (e) { listEl.innerHTML = ""; listEl.appendChild(el("p", { class: "bad" }, e.message)); return; }
        await loadExports();
        renderList();
        const want = selectId || (S.cur && S.cur.id) || (visible()[0] && visible()[0].id);
        if (want) open(want); else { editor.innerHTML = ""; editor.appendChild(el("p", { class: "muted" }, "No post selected.")); }
      }
      async function create(kind) {
        if (S.dirty) await saveD.flush();
        const p = await api.post("/api/posts/new", { kind });
        S.posts.unshift(p);
        if (S.filter === "posted") { S.filter = "draft"; filterSeg.set("draft"); }
        await open(p.id); title.focus(); title.select();
      }
      async function dup() {
        if (!S.cur) return;
        if (S.dirty) await saveD.flush();
        const p = await api.post("/api/posts/duplicate", { id: S.cur.id });
        await load(p.id); ui.toast("Duplicated", "ok");
      }
      async function del() {
        if (!S.cur || !confirm(`Delete "${S.cur.title}"?`)) return;
        S.dirty = false;
        await api.post("/api/posts/delete", { id: S.cur.id });
        S.cur = null; await load();
      }
      async function toggleStatus() {
        if (!S.cur) return;
        if (S.dirty) await saveD.flush();
        const posting = S.cur.status !== "posted";
        const p = await api.post("/api/posts/mark", { id: S.cur.id, status: posting ? "posted" : "draft" });  // server: local date
        const i = S.posts.findIndex((x) => x.id === p.id);
        if (i >= 0) S.posts[i] = p;
        S.cur = JSON.parse(JSON.stringify(p)); fill(S.cur); renderList();
        ui.toast(posting ? `Marked posted on ${p.posted_on}` : "Back to drafts", "ok");
      }
      async function reseed() {
        const r = await api.post("/api/posts/reseed", {});
        ui.toast(r.added.length ? `Restored ${r.added.length} seed draft(s)` : "All seed drafts are already here", "ok");
        await load();
      }
      function copyText() {
        const t = kindSeg.value() === "thread" ? stripBreaks(text.value) : text.value;
        ui.copy(t, "text");
      }
      // "Figures: fig_pilot_miss.png, card mode, 4:5" -> open the Figures tab searching for fig_pilot_miss.png
      function openVisual() {
        const v = visual.value.trim();
        const m = v.match(/^([^:]+):\s*(.*)$/);
        if (!m) return ui.toast("Start the visual with a tab name, e.g. 'Figures: …'", "bad");
        const name = m[1].trim().toLowerCase();
        const t = Object.values(Studio.tabs).find((x) => (x.title || "").toLowerCase() === name || x.id === name);
        if (!t) return ui.toast(`No tab called "${m[1].trim()}"`, "bad");
        const file = m[2].match(/[\w.-]+\.(png|gif|mp4)/);
        const query = file ? file[0] : m[2].split(",")[0].trim();
        Studio._goto = { tab: t.id, query };
        Studio.emit("studio-goto", Studio._goto);
        Studio.show(t.id);
      }

      Studio.on("exports-changed", async () => { await loadExports(); renderMedia(); });
      window.addEventListener("beforeunload", () => { if (S.dirty) saveD.flush(); });
      this._reload = () => loadExports().then(renderMedia);
      load();
    },
    onShow() { this._reload && this._reload(); },
  });
})();
