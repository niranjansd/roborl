// Clips: turn recorded simulator videos into postable GIF / MP4.
// Server side: studio/tabs/clips.py (routes), studio/clips_sources.py (catalog), studio/clips_render.py (layout, encode).
// Three modes share one sidebar (look, overlays, timing, frame, output): Single clip (trim in the player),
// Compare runs (same task + seed from two runs, synced), Grid (N episodes of one task).
(function () {
  "use strict";
  const { el, ui, api } = Studio;

  const CSS = `
.tab-clips .hdr { display:flex; align-items:center; gap:14px; margin-bottom:14px; flex-wrap:wrap; }
.tab-clips .hdr h2 { margin:0; }
.tab-clips .catalog .filters { display:flex; gap:10px; align-items:flex-end; flex-wrap:wrap; margin-bottom:10px; }
.tab-clips .thumbs { display:grid; gap:10px; grid-template-columns:repeat(auto-fill, minmax(176px, 1fr));
  max-height:390px; overflow:auto; padding:2px 4px 2px 2px; }
.tab-clips .thumb { position:relative; }
.tab-clips .thumb img { aspect-ratio:2/1; object-fit:cover; }
.tab-clips .thumb.frames img { object-fit:contain; }
.tab-clips .thumb .cap { flex-wrap:wrap; gap:4px 6px; justify-content:flex-start; }
.tab-clips .thumb .cap b { font-weight:600; }
.tab-clips .thumb .cap .dur { margin-left:auto; color:var(--muted); }
.tab-clips .thumb .num { position:absolute; top:6px; left:6px; background:var(--accent); color:#051018; font-weight:700;
  border-radius:999px; min-width:22px; height:22px; display:flex; align-items:center; justify-content:center; font-size:12px; }
.tab-clips .pill.warn { color:var(--warn); border-color:color-mix(in srgb, var(--warn) 40%, transparent); }
.tab-clips .pill.flip { color:var(--accent); border-color:color-mix(in srgb, var(--accent) 45%, transparent); }
.tab-clips .layout { display:grid; gap:var(--gap); grid-template-columns:minmax(0,1fr) 390px; align-items:start; margin-top:var(--gap); }
@media (max-width:1100px) { .tab-clips .layout { grid-template-columns:1fr; } }
.tab-clips .player { width:100%; background:#000; border-radius:8px; display:block; max-height:58vh; }
.tab-clips .tbar { position:relative; height:16px; background:var(--bg); border:1px solid var(--line); border-radius:5px;
  cursor:pointer; margin-top:8px; }
.tab-clips .tbar .rng { position:absolute; top:0; bottom:0; background:color-mix(in srgb, var(--accent) 30%, transparent);
  border-left:2px solid var(--accent); border-right:2px solid var(--accent); }
.tab-clips .tbar .ph { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--fg); }
.tab-clips .ctl { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:8px; }
.tab-clips .ctl .readout { font-variant-numeric:tabular-nums; min-width:150px; text-align:center; }
.tab-clips .duo { display:grid; gap:10px; grid-template-columns:1fr 1fr; }
.tab-clips .duo.v { grid-template-columns:1fr; }
.tab-clips .duo figure { margin:0; }
.tab-clips .duo figcaption { font-size:12px; margin-top:4px; display:flex; gap:6px; align-items:center; }
.tab-clips .picks { display:grid; gap:8px; grid-template-columns:repeat(auto-fill, minmax(130px, 1fr)); }
.tab-clips .picks .thumb img { aspect-ratio:2/1; }
.tab-clips .side .card + .card { margin-top:var(--gap); }
.tab-clips .side h3 { display:flex; justify-content:space-between; align-items:center; }
.tab-clips .chips { display:flex; gap:6px; flex-wrap:wrap; }
.tab-clips .chips button { background:var(--bg); color:var(--muted); border:1px solid var(--line); font-weight:500; padding:5px 10px; }
.tab-clips .chips button.on { background:var(--panel2); color:var(--fg); border-color:var(--accent); }
.tab-clips .presets { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
.tab-clips .plan { font-size:12px; line-height:1.5; padding:8px 10px; background:var(--bg); border:1px solid var(--line); border-radius:8px; }
.tab-clips .plan .w { color:var(--warn); }
.tab-clips .plan .e { color:var(--bad); }
.tab-clips .go { display:flex; gap:8px; margin-top:10px; }
.tab-clips .go button { flex:1; }
.tab-clips .preview { background:var(--panel2); border:1px solid var(--line); border-radius:var(--r); overflow:hidden; }
.tab-clips .preview .media { border-radius:0; max-height:460px; object-fit:contain; }
.tab-clips .preview .meta { padding:8px 10px; font-size:12px; display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center; }
.tab-clips .kv { display:grid; grid-template-columns:auto 1fr; gap:6px 10px; align-items:center; font-size:12px; color:var(--muted); }
.tab-clips .kv input[type=range] { width:100%; }
.tab-clips .kv .mono { white-space:nowrap; }
.tab-clips .empty { padding:30px; text-align:center; color:var(--muted); }
`;
  const CAMS = [["head", "head"], ["front", "front"], ["left_wrist", "left wrist"], ["right_wrist", "right wrist"]];
  const LOOK = {
    single: { cams: ["head", "front"], arrange: "row", main: "front", strip: true, camLabels: true, badge: "always", labels: true, progress: true, speed: 1, hold: 1 },
    compare: { cams: ["front"], arrange: "row", main: "front", strip: true, camLabels: false, badge: "end", labels: true, progress: true, speed: 2, hold: 1.5 },
    grid: { cams: ["head"], arrange: "row", main: "front", strip: true, camLabels: false, badge: "always", labels: true, progress: true, speed: 1.5, hold: 1 },
  };
  // widths at about native resolution (a camera tile is 256 px; more only upscales and bloats the GIF): measured
  // 2.9 MB single 2x2, 4.3 MB compare, 5.0 MB 2x2 grid (4:5, 247 px cells) at 15 fps / 128 colours (5 MB default fit)
  const DECOR = { single: { width: 540 }, compare: { width: 540 }, grid: { width: 540, aspect: "4:5" } };
  const ALL = CAMS.map((c) => c[0]);
  const PRESETS = [
    ["Landscape 16:9", (m) => ({ look: m === "single" ? { cams: ["head", "front"], arrange: "row" } : {}, decor: { aspect: "16:9", width: m === "single" ? 720 : 640 }, stack: "h" })],
    // square compare: head over front in each panel, the two panels side by side = a square
    ["Square 1:1", (m) => ({ look: m === "single" ? { cams: ALL, arrange: "grid" } : m === "compare" ? { cams: ["head", "front"], arrange: "col" } : {}, decor: { aspect: "1:1", width: m === "grid" ? 600 : 540 }, stack: "h" })],
    ["Vertical 9:16", (m) => ({ look: m === "single" ? { cams: ["head", "front"], arrange: "col" } : m === "grid" ? {} : { cams: ["front"] }, decor: { aspect: "9:16", width: 540 }, stack: "v", cols: 2 })],
    ["Big + insets", (m) => ({ look: { cams: ALL, arrange: "pip", main: "front", camLabels: true }, decor: { aspect: "4:5", width: 540 }, stack: "v" })],
  ];

  const S = {
    mode: "single", cat: null, byId: {}, limit: 60,
    filt: { run: "", task: "", outcome: "all" },
    single: { src: null, trim: [0, 0], loop: true },
    compare: { a: "", b: "", task: "", seed: "", flipsOnly: false, labels: ["", ""], stack: "h", from: "", to: "" },
    grid: { picks: [], cols: 0, from: "", to: "" },
    look: JSON.parse(JSON.stringify(LOOK)),
    out: { format: "gif", fps: 15, colors: 128, dither: true, max_mb: 5, crf: 20 },
    autoTitle: {},
  };

  // ── small helpers ──────────────────────────────────────────────────────
  const fmtS = (s) => `${(+s).toFixed(2)} s`;
  const pill = (txt, cls) => el("span", { class: `pill ${cls || ""}` }, txt);
  const outcomePill = (s) => (s.outcome ? pill(s.outcome, s.success ? "ok" : "bad") : null);
  const sel = (opts, value, onChange, attrs) => {
    const e = el("select", Object.assign({ onchange: () => onChange(e.value) }, attrs || {}),
      opts.map(([v, l]) => el("option", { value: v, selected: String(v) === String(value) }, l)));
    return e;
  };
  const check = (label, value, onChange, title) => el("label", { class: "f inline", title: title || "" },
    el("input", { type: "checkbox", checked: !!value, onchange: (e) => onChange(e.target.checked) }), label);
  const runOf = (id) => (S.cat ? S.cat.runs.find((r) => r.id === id) : null);
  const model = (s) => (s.untrained ? "stub policy" : /^nano/.test(s.policy || "") ? "nano VLA" : s.policy || "policy");
  const evalRuns = () => S.cat.runs.filter((r) => r.kind === "eval");
  const findSrc = (run, task, seed) => S.cat.sources.find((s) => s.run === run && s.task === task && String(s.seed) === String(seed));
  const otherRun = (run) => {
    const rs = evalRuns().filter((r) => r.id !== run && !r.untrained);
    return (rs.find((r) => r.id.replace(/_[^_]+$/, "") === run.replace(/_[^_]+$/, "")) || rs[0] || {}).id || "";
  };
  function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

  Studio.registerTab({
    id: "clips",
    mount(root) {
      if (!document.getElementById("clips-css")) document.head.appendChild(el("style", { id: "clips-css" }, CSS));
      const modeSeg = ui.seg([["single", "Single clip"], ["compare", "Compare runs"], ["grid", "Grid"]], S.mode, (m) => setMode(m));
      const catEl = el("div", { class: "card catalog" });
      const editorEl = el("div", { class: "col" });
      const resultsEl = el("div", { class: "card" });
      const sideEl = el("div", { class: "side" });
      root.append(
        el("div", { class: "hdr" }, el("h2", {}, "Clips"), modeSeg, el("span", { class: "grow" }),
          el("span", { class: "hint" }, "Recorded simulator episodes → GIF / MP4. Exports land in the Library.")),
        catEl, el("div", { class: "layout" }, el("div", { class: "col" }, editorEl, resultsEl), sideEl));

      // results: preview + exports
      const previewBox = ui.jobBox(), exportBox = ui.jobBox();
      const previewSlot = el("div", { class: "col" });
      resultsEl.append(el("h3", {}, "Preview & exports"),
        el("div", { class: "hint", style: { marginBottom: "8px" } },
          "Preview is a fast ≤400 px, ≤10 fps render to scratch (not the Library). Export writes the full file to the Library."),
        previewBox.el, previewSlot, el("div", { style: { height: "10px" } }), exportBox.el);

      // ── catalog ─────────────────────────────────────────────────────────
      async function loadCatalog() {
        try {
          S.cat = await api.get("/api/clips/catalog");
        } catch (e) { catEl.replaceChildren(el("div", { class: "bad" }, `catalog failed: ${e.message}`)); return; }
        S.byId = Object.fromEntries(S.cat.sources.map((s) => [s.id, s]));
        const ev = evalRuns();
        if (!S.filt.run) S.filt.run = (ev.find((r) => /3M$/.test(r.id)) || ev.find((r) => !r.untrained) || S.cat.runs[0] || {}).id || "";
        if (!S.compare.a && ev.length) {
          const good = ev.filter((r) => !r.untrained);
          S.compare.a = (good[0] || ev[0]).id; S.compare.b = otherRun(S.compare.a) || (good[1] || ev[0]).id;
        }
        buildEditor(); renderCatalog(); buildSide();
      }

      function flipsBetween(a, b) {
        const out = new Set();
        for (const s of S.cat.sources) if (s.run === a) {
          const t = findSrc(b, s.task, s.seed);
          if (t && t.success !== s.success) out.add(`${s.task}|${s.seed}`);
        }
        return out;
      }

      function renderCatalog() {
        if (!S.cat) return;
        const f = S.filt, run = runOf(f.run) || {};
        const runSel = sel(S.cat.runs.map((r) => [r.id, r.kind === "eval" ? `${r.label} · ${r.k}/${r.n} success${r.untrained ? " (stub)" : ""}` : `${r.label} (${r.n})`]),
          f.run, (v) => { f.run = v; f.task = ""; S.limit = 60; renderCatalog(); });
        const tasks = run.kind === "eval" ? run.tasks.map((t) => [t.task, `${t.task} · ${t.k}/${t.n}`])
          : [...new Set(S.cat.sources.filter((s) => s.run === f.run && s.task).map((s) => s.task))].map((t) => [t, t]);
        const taskSel = sel([["", "all tasks"], ...tasks], f.task, (v) => { f.task = v; S.limit = 60; renderCatalog(); });
        const outSeg = ui.seg([["all", "all"], ["success", "success"], ["fail", "fail"]], f.outcome, (v) => { f.outcome = v; renderCatalog(); });
        let list = S.cat.sources.filter((s) => s.run === f.run && (!f.task || s.task === f.task));
        if (run.kind === "eval" && f.outcome !== "all") list = list.filter((s) => s.success === (f.outcome === "success"));
        const flips = S.mode === "compare" && run.kind === "eval"
          ? flipsBetween(f.run, f.run === S.compare.a ? S.compare.b : S.compare.a) : null;
        const contact = f.task && run.contact && run.contact[f.task];
        const thumbs = el("div", { class: "thumbs" });
        for (const s of list.slice(0, S.limit)) thumbs.appendChild(thumb(s, flips));
        if (list.length > S.limit) thumbs.appendChild(el("button", { class: "ghost", onclick: () => { S.limit += 120; renderCatalog(); } }, `show ${list.length - S.limit} more`));
        if (!list.length) thumbs.appendChild(el("div", { class: "empty" }, "No episodes match."));
        const hint = S.mode === "single" ? "Click an episode to edit it." : S.mode === "compare"
          ? "Click an episode to compare it with the same seed in the other run." + (flips ? ` ${flips.size} seed(s) flipped outcome.` : "")
          : "Click episodes to add / remove them (order = click order, up to 9).";
        catEl.replaceChildren(
          el("div", { class: "filters" },
            el("label", { class: "f" }, "Run", runSel), el("label", { class: "f" }, "Task", taskSel),
            run.kind === "eval" ? el("label", { class: "f" }, "Outcome", outSeg) : null,
            el("span", { class: "grow" }),
            contact ? el("a", { href: contact, target: "_blank", class: "small" }, "contact sheet ↗") : null,
            el("span", { class: "hint" }, `${list.length} episode(s). ${hint}`)),
          thumbs);
      }

      function thumb(s, flips) {
        const picked = S.mode === "grid" ? S.grid.picks.indexOf(s.id) : -1;
        const isSel = (S.mode === "single" && S.single.src === s.id) || picked >= 0 ||
          (S.mode === "compare" && s.task === S.compare.task && String(s.seed) === String(S.compare.seed) && (s.run === S.compare.a || s.run === S.compare.b));
        const cap = s.kind === "eval"
          ? [el("b", {}, s.task && !S.filt.task ? `${s.task} ${s.seed}` : `seed ${s.seed}`), outcomePill(s),
             flips && flips.has(`${s.task}|${s.seed}`) ? pill("flipped", "flip") : null, el("span", { class: "dur" }, fmtS(s.duration_s))]
          : [el("b", {}, s.kind === "play" ? `${s.task} s${s.seed}` : (s.task ? `${s.task} s${s.seed}` : s.stamp.slice(11))),
             pill(s.policy.split(":")[0].replace("_", " "), s.untrained ? "warn" : ""), el("span", { class: "dur" }, s.kind === "frames" ? `${s.frames} shots` : `${s.frames} fr`)];
        return el("div", { class: `thumb ${s.kind} ${isSel ? "sel" : ""}`, title: `${s.run_label} · ${s.task} · seed ${s.seed ?? "?"}${s.stamp ? " · " + s.stamp : ""}\n${s.policy || ""}`, onclick: () => pick(s) },
          el("img", { src: s.poster, loading: "lazy", alt: "" }),
          picked >= 0 ? el("div", { class: "num" }, String(picked + 1)) : null,
          el("div", { class: "cap" }, cap));
      }

      function pick(s) {
        if (S.mode === "single") {
          S.single.src = s.id; S.single.trim = [0, Math.max(0, s.frames - 1)];
          autoTitle("single", s.kind === "eval" ? `${s.task}: ${model(s)}, ${s.run_label}` : `${s.task || "Headless"} · ${s.policy}`);
        } else if (S.mode === "compare") {
          if (s.kind !== "eval") return ui.toast("Compare works on eval runs", "bad");
          const c = S.compare;
          if (s.run !== c.a && s.run !== c.b) { c.a = s.run; c.b = otherRun(s.run); }
          c.task = s.task; c.seed = String(s.seed);
        } else {
          const p = S.grid.picks, i = p.indexOf(s.id);
          if (i >= 0) p.splice(i, 1);
          else {
            const first = p.length ? S.byId[p[0]] : null;
            if (first && (first.w !== s.w || first.h !== s.h || first.kind !== s.kind)) return ui.toast("A grid needs episodes of one kind of video", "bad");
            if (p.length >= 9) return ui.toast("Up to 9 episodes", "bad");
            p.push(s.id);
          }
        }
        previewSlot.replaceChildren();
        buildEditor(); renderCatalog(); buildSide();
      }

      function autoTitle(mode, title) {
        const f = decorFor(mode), cur = f.value().title;
        if (!cur || cur === S.autoTitle[mode]) { f.set({ title }); S.autoTitle[mode] = title; }
      }

      // ── editor (left) ───────────────────────────────────────────────────
      let player = null;  // {video, cleanup}
      function buildEditor() {
        if (player && player.cleanup) player.cleanup();
        player = null;
        if (!S.cat) return;
        editorEl.replaceChildren(S.mode === "single" ? singleEditor() : S.mode === "compare" ? compareEditor() : gridEditor());
        refreshPlan();
      }

      function singleEditor() {
        const s = S.byId[S.single.src];
        if (!s) return el("div", { class: "card empty" }, "Pick an episode in the catalog above.");
        const st = S.single, fps = s.fps, n = s.frames;
        const v = el("video", { class: "player", src: s.url, muted: true, playsinline: true, controls: true, preload: "auto" });
        v.playbackRate = S.look.single.speed;
        const rng = el("div", { class: "rng" }), ph = el("div", { class: "ph" });
        const bar = el("div", { class: "tbar", title: "click to seek" }, rng, ph);
        const readout = el("span", { class: "readout mono" });
        const trimInfo = el("div", { class: "hint" });
        const cur = () => Math.max(0, Math.min(n - 1, Math.floor(v.currentTime * fps + 1e-3)));
        const seek = (i) => { v.currentTime = (Math.max(0, Math.min(n - 1, i)) + 0.5) / fps; };
        const draw = () => {
          const i = cur(), [a, b] = st.trim;
          readout.textContent = `frame ${i} / ${n - 1} · ${fmtS(i / fps)}`;
          rng.style.left = `${(a / n) * 100}%`; rng.style.width = `${((b - a + 1) / n) * 100}%`;
          ph.style.left = `${(Math.min(v.currentTime * fps, n) / n) * 100}%`;
          const len = b - a + 1, dur = len / fps;
          trimInfo.textContent = `in ${a} → out ${b}: ${len} frames = ${fmtS(dur)} of episode, ${fmtS(dur / S.look.single.speed)} at ${S.look.single.speed}× (+ ${S.look.single.hold} s hold). ` +
            `Keys: , . step a frame · i / o set in / out · space play.`;
        };
        const setTrim = (a, b) => { st.trim = [Math.max(0, Math.min(a, n - 1)), Math.max(0, Math.min(b, n - 1))]; if (st.trim[0] > st.trim[1]) st.trim.reverse(); draw(); refreshPlan(); };
        bar.addEventListener("click", (e) => { const r = bar.getBoundingClientRect(); seek(Math.floor(((e.clientX - r.left) / r.width) * n)); });
        let raf = 0;
        const tick = () => {
          draw();
          if (st.loop && !v.paused && cur() > st.trim[1]) seek(st.trim[0]);
          raf = v.paused ? 0 : requestAnimationFrame(tick);
        };
        v.addEventListener("play", () => {
          if (st.loop && (cur() < st.trim[0] || cur() >= st.trim[1])) seek(st.trim[0]);
          v.playbackRate = S.look.single.speed;
          if (!raf) raf = requestAnimationFrame(tick);
        });
        ["seeked", "pause", "loadeddata", "timeupdate"].forEach((ev) => v.addEventListener(ev, draw));
        v.addEventListener("loadeddata", () => seek(st.trim[0]), { once: true });
        const onKey = (e) => {
          if (S.mode !== "single" || !root.classList.contains("active")) return;
          if (/^(INPUT|TEXTAREA|SELECT|VIDEO|BUTTON)$/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
          const k = e.key;
          if (k === "," || (k === "ArrowLeft" && e.shiftKey)) { v.pause(); seek(cur() - 1); }
          else if (k === "." || (k === "ArrowRight" && e.shiftKey)) { v.pause(); seek(cur() + 1); }
          else if (k === "i") setTrim(cur(), st.trim[1]);
          else if (k === "o") setTrim(st.trim[0], cur());
          else if (k === " ") { v.paused ? v.play() : v.pause(); }
          else return;
          e.preventDefault();
        };
        document.addEventListener("keydown", onKey);
        player = { video: v, cleanup: () => { document.removeEventListener("keydown", onKey); cancelAnimationFrame(raf); v.pause(); v.removeAttribute("src"); v.load(); } };
        const B = (label, fn, title, cls) => el("button", { class: `ghost small ${cls || ""}`, title: title || "", onclick: fn }, label);
        const info = s.kind === "eval"
          ? [el("b", {}, `${s.task} · seed ${s.seed}`), pill(s.run_label), outcomePill(s),
             el("span", { class: "hint" }, `${s.steps} steps · ${s.termination === "budget" ? "ran out of time" : s.termination} · ${model(s)}`)]
          : [el("b", {}, s.kind === "play" ? `${s.task} · seed ${s.seed} · live play` : `headless · ${s.stamp}`), pill(s.policy, s.untrained ? "warn" : ""),
             el("span", { class: "hint" }, s.kind === "play" ? `${n} policy calls at ${fps} fps · ${s.stamp}` : `${n} snapshots, ${1 / fps} s each`)];
        draw();
        return el("div", { class: "card" },
          el("div", { class: "row", style: { alignItems: "center", gap: "8px", marginBottom: "8px" } }, info),
          zoomWrap(v, { src: s.url, kind: "video", title: `${s.task} seed ${s.seed} · ${s.run_label} (source video)` }), bar,
          el("div", { class: "ctl" },
            B("⇤ in", () => seek(st.trim[0]), "go to the in point"), B("−1", () => { v.pause(); seek(cur() - 1); }, "previous frame (,)"),
            readout, B("+1", () => { v.pause(); seek(cur() + 1); }, "next frame (.)"), B("out ⇥", () => seek(st.trim[1]), "go to the out point"),
            el("span", { class: "grow" }),
            el("button", { class: "small", onclick: () => setTrim(cur(), st.trim[1]), title: "i" }, "set in"),
            el("button", { class: "small", onclick: () => setTrim(st.trim[0], cur()), title: "o" }, "set out"),
            B("reset", () => setTrim(0, n - 1), "whole episode"),
            check("loop in→out", st.loop, (x) => { st.loop = x; })),
          trimInfo);
      }

      function compareEditor() {
        const c = S.compare, ev = evalRuns();
        if (ev.length < 2) return el("div", { class: "card empty" }, "Compare needs two eval runs.");
        const shared = S.cat.sources.filter((s) => s.run === c.a && findSrc(c.b, s.task, s.seed));
        const tasks = [...new Set(shared.map((s) => s.task))];
        if (!tasks.includes(c.task)) c.task = tasks[0] || "";
        const flips = flipsBetween(c.a, c.b);
        let seeds = shared.filter((s) => s.task === c.task).map((s) => {
          const t = findSrc(c.b, s.task, s.seed), f = flips.has(`${s.task}|${s.seed}`);
          return { seed: String(s.seed), f, label: `${s.seed} · ${s.outcome} → ${t.outcome}${f ? "  ★ flipped" : ""}` };
        });
        if (c.flipsOnly) seeds = seeds.filter((x) => x.f);
        seeds.sort((x, y) => (y.f - x.f) || (x.seed < y.seed ? -1 : 1));
        if (!seeds.some((x) => x.seed === c.seed)) c.seed = (seeds[0] || {}).seed || "";
        const A = findSrc(c.a, c.task, c.seed), Bs = findSrc(c.b, c.task, c.seed);
        const rerender = () => { buildEditor(); renderCatalog(); };
        const runOpts = ev.map((r) => [r.id, `${r.label}${r.untrained ? " (stub)" : ""}`]);
        const top = el("div", { class: "row", style: { alignItems: "flex-end", gap: "10px" } },
          el("label", { class: "f" }, "Run A", sel(runOpts, c.a, (v) => { c.a = v; rerender(); })),
          el("label", { class: "f" }, "Run B", sel(runOpts, c.b, (v) => { c.b = v; rerender(); })),
          el("label", { class: "f" }, "Task", sel(tasks.map((t) => [t, `${t} · ${[...flips].filter((k) => k.startsWith(t + "|")).length} flipped`]), c.task, (v) => { c.task = v; c.seed = ""; rerender(); })),
          el("label", { class: "f" }, "Seed (outcome A → B)", sel(seeds.map((x) => [x.seed, x.label]), c.seed, (v) => { c.seed = v; rerender(); })),
          check("flipped only", c.flipsOnly, (x) => { c.flipsOnly = x; rerender(); }));
        if (!A || !Bs) return el("div", { class: "card col" }, top, el("div", { class: "empty" }, "No shared seed for this pair."));
        autoTitle("compare", `${c.task}, same scene: ${c.labels[0] || A.run_label} vs ${c.labels[1] || Bs.run_label}`);
        const lab = (k, s) => el("input", { type: "text", value: c.labels[k], placeholder: s.run_label, oninput: (e) => { c.labels[k] = e.target.value; refreshPlan(); } });
        const vids = [A, Bs].map((s) => el("video", { class: "player", src: s.url, muted: true, playsinline: true, preload: "auto" }));
        const dur = Math.max(A.duration_s, Bs.duration_s) + 1;
        const scrub = el("input", { type: "range", min: 0, max: dur, step: 0.05, value: 0, style: { flex: 1 } });
        const tlab = el("span", { class: "mono small" }, "0.00 s");
        const setT = (t) => { vids.forEach((v) => { v.currentTime = Math.min(t, (v.duration || dur) - 0.02); }); tlab.textContent = fmtS(t); };
        scrub.addEventListener("input", () => { vids.forEach((v) => v.pause()); setT(+scrub.value); });
        let raf = 0;
        const tick = () => { const t = Math.max(...vids.map((v) => v.currentTime)); scrub.value = t; tlab.textContent = fmtS(t); raf = vids.some((v) => !v.paused) ? requestAnimationFrame(tick) : 0; };
        const playBoth = () => {
          const t0 = +scrub.value >= dur - 1.05 ? 0 : +scrub.value;
          setT(t0); vids.forEach((v) => { v.playbackRate = S.look.compare.speed; v.play(); });
          if (!raf) raf = requestAnimationFrame(tick);
        };
        player = { cleanup: () => { cancelAnimationFrame(raf); vids.forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); }); } };
        const fig = (s, v, k) => el("figure", {}, zoomWrap(v, { src: s.url, kind: "video", title: `${s.task} seed ${s.seed} · ${s.run_label}` }), el("figcaption", {}, el("b", {}, `${k}: ${c.labels[k === "A" ? 0 : 1] || s.run_label}`), outcomePill(s),
          el("span", { class: "hint" }, `${s.steps} steps${s.termination === "budget" ? ", out of time" : ""}`)));
        const stackSeg = ui.seg([["h", "side by side"], ["v", "stacked"]], c.stack, (v) => { c.stack = v; duo.className = `duo ${v}`; refreshPlan(); });
        const duo = el("div", { class: `duo ${c.stack}` }, fig(A, vids[0], "A"), fig(Bs, vids[1], "B"));
        return el("div", { class: "card col" }, top,
          el("div", { class: "row", style: { alignItems: "flex-end", gap: "10px" } },
            el("label", { class: "f grow" }, "Label A", lab(0, A)), el("label", { class: "f grow" }, "Label B", lab(1, Bs)),
            el("label", { class: "f" }, "Layout", stackSeg)),
          duo,
          el("div", { class: "ctl" }, el("button", { class: "small", onclick: playBoth }, "▶ play both"),
            el("button", { class: "ghost small", onclick: () => vids.forEach((v) => v.pause()) }, "pause"),
            el("button", { class: "ghost small", onclick: () => { vids.forEach((v) => v.pause()); scrub.value = 0; setT(0); } }, "⟲"),
            scrub, tlab),
          spanInputs(c),
          el("div", { class: "hint" }, "Both episodes start together; the shorter one holds its last frame until the longer one ends."));
      }

      function spanInputs(o) {
        const num = (k, ph) => el("input", { type: "number", min: 0, step: 0.5, value: o[k], placeholder: ph, style: { width: "84px" }, oninput: (e) => { o[k] = e.target.value; refreshPlan(); } });
        return el("div", { class: "row", style: { alignItems: "flex-end", gap: "10px" } },
          el("label", { class: "f" }, "From s", num("from", "0")), el("label", { class: "f" }, "To s", num("to", "end")),
          el("span", { class: "hint", style: { alignSelf: "center" } }, "Cut every episode to this window of episode time (blank = whole)."));
      }

      function gridEditor() {
        const g = S.grid, picks = g.picks.map((id) => S.byId[id]).filter(Boolean);
        const quick = (label, nOk, nFail) => el("button", { class: "ghost small", onclick: () => {
          const f = S.filt, pool = S.cat.sources.filter((s) => s.run === f.run && s.kind === "eval" && (!f.task || s.task === f.task));
          if (!f.task) return ui.toast("Pick a task in the catalog filter first", "bad");
          const ok = pool.filter((s) => s.success).slice(0, nOk), bad = pool.filter((s) => !s.success).slice(0, nFail);
          g.picks = [...ok, ...bad].map((s) => s.id);
          if (!g.picks.length) ui.toast("No such episodes in this run / task", "bad");
          const s0 = S.byId[g.picks[0]];
          if (s0) autoTitle("grid", `${s0.task}: ${g.picks.length} episodes · ${model(s0)}, ${s0.run_label}`);
          renderCatalog(); buildEditor();
        } }, label);
        const colsSeg = ui.seg([[0, "auto"], [1, "1"], [2, "2"], [3, "3"], [4, "4"]], g.cols, (v) => { g.cols = v; refreshPlan(); });
        const list = el("div", { class: "picks" }, picks.map((s, i) => el("div", { class: "thumb sel", title: "click to remove", onclick: () => pick(s) },
          el("img", { src: s.poster, alt: "" }), el("div", { class: "num" }, String(i + 1)),
          el("div", { class: "cap" }, el("b", {}, `seed ${s.seed ?? s.stamp.slice(11)}`), outcomePill(s)))));
        if (picks.length) autoTitle("grid", `${picks[0].task}: ${picks.length} episodes · ${model(picks[0])}, ${picks[0].run_label}`);
        return el("div", { class: "card col" },
          el("div", { class: "row", style: { alignItems: "center", gap: "8px" } }, el("b", {}, `Grid: ${picks.length} episode(s)`),
            el("span", { class: "grow" }), quick("4 successes", 4, 0), quick("4 failures", 0, 4), quick("2 + 2", 2, 2), quick("9 mixed", 5, 4),
            el("button", { class: "ghost small", onclick: () => { g.picks = []; renderCatalog(); buildEditor(); } }, "clear")),
          picks.length ? list : el("div", { class: "empty" }, "Click episodes in the catalog, or use a quick pick (uses the run + task filter)."),
          el("div", { class: "row", style: { alignItems: "flex-end", gap: "10px" } }, el("label", { class: "f" }, "Columns", colsSeg)),
          spanInputs(g),
          el("div", { class: "hint" }, "All cells start together; finished episodes hold their last frame. Labels show each seed."));
      }

      // ── sidebar ─────────────────────────────────────────────────────────
      const forms = {};
      function decorFor(mode) {
        if (!forms[mode]) {
          forms[mode] = ui.decorForm(Object.assign({ title: "", caption: "", aspect: "native" }, DECOR[mode]),
            { aspects: [["native", "native"], ["1:1", "1:1"], ["4:5", "4:5"], ["16:9", "16:9"], ["9:16", "9:16"]] });
          forms[mode].el.addEventListener("input", () => refreshPlan());
          forms[mode].el.addEventListener("click", () => setTimeout(refreshPlan, 0));
        }
        return forms[mode];
      }

      function buildSide() {
        const L = S.look[S.mode], o = S.out, m = S.mode;
        const src = m === "single" ? S.byId[S.single.src] : m === "compare" ? findSrc(S.compare.a, S.compare.task, S.compare.seed) : S.byId[S.grid.picks[0]];
        const avail = src ? src.cams : ALL, noCams = src && src.kind === "frames";
        const ch = () => { refreshPlan(); };
        const camChips = el("div", { class: "chips" }, CAMS.filter(([c]) => avail.includes(c)).map(([c, label]) => el("button", {
          type: "button", class: L.cams.includes(c) ? "on" : "", onclick: (e) => {
            const i = L.cams.indexOf(c);
            if (i >= 0 && L.cams.length > 1) L.cams.splice(i, 1); else if (i < 0) L.cams = ALL.filter((x) => x === c || L.cams.includes(x));
            buildSide();
          } }, label)));
        const arrange = ui.seg([["row", "row"], ["col", "column"], ["grid", "2×2 grid"], ["pip", "big + insets"]], L.arrange, (v) => { L.arrange = v; buildSide(); });
        const mainSeg = ui.seg(CAMS.filter(([c]) => L.cams.includes(c)).map(([c, l]) => [c, l.replace(" wrist", "")]), L.main, (v) => { L.main = v; ch(); });
        const speed = ui.seg([[0.5, "0.5×"], [1, "1×"], [1.5, "1.5×"], [2, "2×"], [3, "3×"], [4, "4×"]], L.speed, (v) => { L.speed = v; if (player && player.video) player.video.playbackRate = v; buildEditorInfo(); ch(); });
        const holdOut = el("span", { class: "mono" }, `${L.hold.toFixed(1)} s`);
        const hold = el("input", { type: "range", min: 0, max: 3, step: 0.25, value: L.hold, oninput: (e) => { L.hold = +e.target.value; holdOut.textContent = `${L.hold.toFixed(1)} s`; ch(); } });
        const badge = ui.seg([["off", "off"], ["always", "always"], ["end", "at finish"]], L.badge, (v) => { L.badge = v; ch(); });
        const fmt = ui.seg([["gif", "GIF"], ["mp4", "MP4"], ["both", "both"]], o.format, (v) => { o.format = v; buildSide(); });
        const fpsOut = el("span", { class: "mono" });
        const syncFps = () => (fpsOut.textContent = o.format === "mp4" ? `${o.fps} fps` : `${o.fps} fps (GIF plays ${(100 / Math.round(100 / o.fps)).toFixed(1)})`);
        const fps = el("input", { type: "range", min: 8, max: 25, step: 1, value: o.fps, oninput: (e) => { o.fps = +e.target.value; syncFps(); ch(); } });
        syncFps();
        const colors = sel([[64, "64"], [96, "96"], [128, "128"], [192, "192"], [256, "256"]], o.colors, (v) => { o.colors = +v; ch(); });
        const fit = el("input", { type: "number", min: 0, max: 100, step: 0.5, value: o.max_mb, style: { width: "80px" }, oninput: (e) => { o.max_mb = +e.target.value || 0; ch(); } });
        const crf = ui.seg([[18, "high"], [22, "standard"], [27, "small"]], o.crf <= 19 ? 18 : o.crf >= 25 ? 27 : 22, (v) => { o.crf = v; });
        const hasGif = o.format !== "mp4", hasMp4 = o.format !== "gif";
        const presets = el("div", { class: "presets" }, PRESETS.filter(([n]) => !(n === "Big + insets" && m === "grid")).map(([name, fn]) => el("button", { class: "ghost small", onclick: () => {
          const p = fn(m); Object.assign(L, p.look || {}); decorFor(m).set(p.decor || {});
          if (m === "compare" && p.stack) S.compare.stack = p.stack;
          if (m === "grid" && p.cols !== undefined && p.decor.aspect === "9:16") S.grid.cols = 2;
          buildSide(); buildEditor();
        } }, name)));
        sideEl.replaceChildren(
          el("div", { class: "card" }, el("h3", {}, "Look"), presets,
            noCams ? el("div", { class: "hint" }, "Headless snapshots are one full view: no camera layout.") : el("div", { class: "col" },
              el("label", { class: "f" }, "Cameras", camChips),
              el("label", { class: "f" }, "Arrange", arrange),
              L.arrange === "pip" && L.cams.length > 1 ? el("label", { class: "f" }, "Big camera", mainSeg) : null,
              el("div", { class: "row", style: { gap: "14px" } },
                check("remove header strip", L.strip, (x) => { L.strip = x; ch(); }, "the caption strip baked into the video (task, seed, outcome, step)"),
                check("camera names", L.camLabels, (x) => { L.camLabels = x; ch(); })),
              el("div", { class: "hint" }, "Square / vertical posts: a 2×2 grid or one camera reads better than a thin strip."))),
          el("div", { class: "card" }, el("h3", {}, "Overlays"), el("div", { class: "col" },
            el("label", { class: "f" }, "Outcome (from index.csv)", badge),
            el("div", { class: "hint" }, m === "single" ? "A SUCCESS / FAIL pill on the video." : "The label strip fills green (SUCCESS) or red (FAIL); \"at finish\" = when that episode ends."),
            el("div", { class: "row", style: { gap: "14px" } },
              m !== "single" ? check("episode labels", L.labels, (x) => { L.labels = x; ch(); }) : null,
              check("progress bar", L.progress, (x) => { L.progress = x; ch(); }, "thin bar: how far through the episode; turns green / red when it ends")))),
          el("div", { class: "card" }, el("h3", {}, "Timing"), el("div", { class: "kv" },
            "Speed", speed, "Hold end", el("div", { class: "row", style: { gap: "8px", alignItems: "center", flexWrap: "nowrap" } }, hold, holdOut))),
          el("div", { class: "card" }, el("h3", {}, "Frame"), decorFor(m).el),
          el("div", { class: "card" }, el("h3", {}, "Output"), el("div", { class: "kv" },
            "Format", fmt,
            "FPS", el("div", { class: "col", style: { gap: "2px" } }, fps, fpsOut),
            hasGif ? "Colours" : null, hasGif ? el("div", { class: "row", style: { gap: "12px", alignItems: "center" } }, colors, check("dither", o.dither, (x) => { o.dither = x; ch(); })) : null,
            hasGif ? "Fit GIF" : null, hasGif ? el("div", { class: "row", style: { gap: "8px", alignItems: "center" } }, fit, el("span", { class: "hint" }, "MB (0 = off). X takes ≤ 15 MB; ≤ 5 MB loads fast.")) : null,
            hasMp4 ? "MP4" : null, hasMp4 ? crf : null),
            el("div", { style: { height: "10px" } }), planEl,
            el("div", { class: "go" }, previewBtn, exportBtn)));
        refreshPlan();
      }
      function buildEditorInfo() { if (S.mode === "single" && player && player.video) player.video.dispatchEvent(new Event("timeupdate")); }

      // ── spec, plan, preview, export ─────────────────────────────────────
      function spec() {
        const m = S.mode, L = S.look[m];
        const sp = { mode: m, speed: L.speed, hold_s: L.hold,
          view: { cams: L.cams, arrange: L.arrange, main: L.main, strip_header: L.strip, cam_labels: L.camLabels },
          overlay: { badge: L.badge, labels: L.labels, progress: L.progress },
          decor: decorFor(m).value(), out: Object.assign({}, S.out) };
        const win = (o) => (o.from !== "" || o.to !== "" ? [o.from === "" ? 0 : +o.from, o.to === "" ? null : +o.to] : null);
        if (m === "single") { if (!S.single.src) return null; sp.sources = [S.single.src]; sp.trim = S.single.trim.slice(); }
        else if (m === "compare") {
          const c = S.compare, A = findSrc(c.a, c.task, c.seed), B = findSrc(c.b, c.task, c.seed);
          if (!A || !B) return null;
          sp.sources = [A.id, B.id]; sp.labels = [c.labels[0] || A.run_label, c.labels[1] || B.run_label]; sp.stack = c.stack; sp.trim_s = win(c);
        } else { if (!S.grid.picks.length) return null; sp.sources = S.grid.picks.slice(); sp.cols = S.grid.cols; sp.trim_s = win(S.grid); }
        return sp;
      }

      const planEl = el("div", { class: "plan" }, "…");
      const previewBtn = el("button", { class: "ghost", onclick: () => go(true) }, "Preview");
      const exportBtn = el("button", { onclick: () => go(false) }, "Export");
      let planSeq = 0;
      const refreshPlan = debounce(async () => {
        const sp = spec(), seq = ++planSeq;
        if (!sp) { planEl.replaceChildren(el("span", { class: "muted" }, S.mode === "grid" ? "Pick episodes for the grid." : "Pick an episode.")); previewBtn.disabled = exportBtn.disabled = true; return; }
        try {
          const p = await api.post("/api/clips/plan", sp);
          if (seq !== planSeq) return;
          previewBtn.disabled = exportBtn.disabled = false;
          const fmt = S.out.format === "both" ? "GIF + MP4" : S.out.format.toUpperCase();
          planEl.replaceChildren(el("div", {}, el("b", {}, `${p.w} × ${p.h} px`), ` · ${fmtS(p.duration_s)} · ${p.frames} frames at ${(+p.fps).toFixed(1)} fps · ${fmt}`),
            ...p.warnings.map((w) => el("div", { class: "w" }, "⚠ " + w)));
        } catch (e) {
          if (seq !== planSeq) return;
          previewBtn.disabled = exportBtn.disabled = true;
          planEl.replaceChildren(el("div", { class: "e" }, e.message));
        }
      }, 180);

      async function go(preview) {
        const sp = spec();
        if (!sp) return;
        previewBtn.disabled = exportBtn.disabled = true;
        try {
          if (preview) {
            const res = await previewBox.run("/api/clips/preview", sp);
            const p = res && res.preview;
            if (p) previewSlot.replaceChildren(previewCard(p));
          } else {
            const res = await exportBox.run("/api/clips/render", sp);
            const recs = (res && res.exports) || [];
            for (const r of recs) {
              const fit = r.meta && r.meta.fit;
              if (fit && fit.attempt > 1) ui.toast(`GIF fitted under ${fit.max_mb} MB: ${Math.round(fit.scale * 100)}% size, ${Math.round(fit.fps)} fps, ${fit.colors} colours${fit.failed ? " (still over!)" : ""}`, fit.failed ? "bad" : "ok");
            }
            if (recs.length) ui.toast(`Exported ${recs.map((r) => `${r.kind.toUpperCase()} ${ui.fmtBytes(r.bytes)}`).join(" + ")} to the Library`, "ok");
          }
        } catch (e) { /* jobBox already shows the error */ }
        finally { previewBtn.disabled = exportBtn.disabled = false; }
      }

      function zoomWrap(media, opts) {
        const w = el("div", { class: "clip-zoomwrap" }, media);
        if (ui.zoom) ui.zoom.button(w, opts);
        return w;
      }

      function previewCard(p) {
        const media = p.kind === "mp4"
          ? el("video", { class: "media", src: p.url, controls: true, loop: true, muted: true, autoplay: true, playsinline: true })
          : el("img", { class: "media checker", src: p.url, alt: "preview" });
        const zo = { src: p.url, kind: p.kind === "mp4" ? "video" : "image", title: "preview (low-res: export for full size)" };
        if (p.kind !== "mp4" && ui.zoom) ui.zoom.attach(media, zo);
        const f = p.full, lim = S.out.max_mb;
        const est = p.est_gif_mb != null ? `≈ ${p.est_gif_mb} MB GIF (rough)` + (lim && p.est_gif_mb > lim ? `: over ${lim} MB, the fit will shrink it` : "") : "";
        return el("div", { class: "preview" }, zoomWrap(media, zo),
          el("div", { class: "meta" }, pill("PREVIEW"), el("span", {}, `${p.w}×${p.h} · ${p.frames} fr · ${ui.fmtBytes(p.bytes)}`),
            el("span", { class: "hint" }, `full export: ${f.w}×${f.h}, ${f.frames} frames, ${fmtS(f.duration_s)}${est ? " · " + est : ""}`),
            el("span", { class: "grow" }), el("button", { class: "small", onclick: () => go(false) }, "export this")));
      }

      // ── modes ───────────────────────────────────────────────────────────
      function setMode(m) {
        S.mode = m; modeSeg.set(m);
        previewSlot.replaceChildren();
        buildEditor(); renderCatalog(); buildSide();
      }

      this._reload = loadCatalog;
      loadCatalog();
    },
    onShow() { /* the catalog rescans on the server when files change; reload only on demand */ },
  });
})();
