// Sim renders: pick a recorded eval episode, re-render it cinematically in the simulator (bit-exact replay, software
// GL), preview the frames, then export through the shared Decor framing as GIF / MP4. Server side: studio/tabs/sim.py
// (routes) + studio/sim_render.py (the renderer, in the simulator venv).
(function () {
  "use strict";
  const { el, ui, api } = Studio;

  const CSS = `
.tab-sim h2 { margin: 0; }
.tab-sim .chips { display: flex; flex-wrap: wrap; gap: 4px; }
.tab-sim .chip { min-width: 34px; padding: 4px 6px; border-radius: 6px; font-size: 12px; font-weight: 600;
  background: var(--bg); border: 1px solid var(--line); cursor: pointer; text-align: center; }
.tab-sim .chip.ok { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 45%, transparent); }
.tab-sim .chip.bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 40%, transparent); }
.tab-sim .chip.sel { background: var(--panel2); box-shadow: 0 0 0 2px var(--accent); }
.tab-sim .tasks { display: flex; flex-wrap: wrap; gap: 6px; }
.tab-sim .tasks button { background: var(--bg); color: var(--fg); border: 1px solid var(--line); font-weight: 500;
  padding: 5px 10px; }
.tab-sim .tasks button.on { background: var(--panel2); border-color: var(--accent); }
.tab-sim .tasks button small { color: var(--muted); margin-left: 6px; }
.tab-sim .epinfo { display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }
.tab-sim .epinfo video { width: 300px; max-width: 100%; border-radius: 6px; background: #000; }
.tab-sim .kv { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; font-size: 13px; }
.tab-sim .kv b { color: var(--muted); font-weight: 500; }
.tab-sim .stage { position: relative; background: #000; border-radius: 8px; overflow: hidden; }
.tab-sim .stage img { width: 100%; display: block; }
.tab-sim .stage .empty { aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center;
  color: var(--muted); padding: 20px; text-align: center; }
.tab-sim .controls { display: flex; gap: 10px; align-items: center; margin-top: 8px; }
.tab-sim .controls input[type=range] { flex: 1; }
.tab-sim .strip { display: grid; grid-template-columns: repeat(12, 1fr); gap: 4px; margin-top: 8px; }
.tab-sim .strip img { width: 100%; border-radius: 4px; cursor: pointer; opacity: .8; display: block; }
.tab-sim .strip img.on { opacity: 1; outline: 2px solid var(--accent); }
.tab-sim .stills { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.tab-sim .stills img { width: 100%; border-radius: 6px; cursor: zoom-in; display: block; }
.tab-sim .opts { display: flex; gap: 12px 16px; flex-wrap: wrap; align-items: flex-end; }
.tab-sim select { min-width: 0; }
.tab-sim .cached { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; }
.tab-sim .cached .thumb img { aspect-ratio: auto; }
.tab-sim .cached .cap { flex-direction: column; align-items: flex-start; gap: 2px; }
.tab-sim .num { width: 74px; }
.tab-sim .verdict { font-size: 12px; }
`;

  const pretty = (t) => t.replace(/([a-z])([A-Z])/g, "$1 $2");
  const fmtS = (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function pollJob(jid, onProgress) {
    for (let delay = 300; ; delay = Math.min(1200, delay * 1.25)) {
      await sleep(delay);
      const j = await api.get(`/api/jobs/${jid}`);
      onProgress && onProgress(j);
      if (j.state === "done") { Studio.refreshJobs(); return j.result; }
      if (j.state === "error") { Studio.refreshJobs(); throw new Error(j.error || "job failed"); }
    }
  }

  Studio.registerTab({
    id: "sim",
    mount(root) {
      root.appendChild(el("style", {}, CSS));
      const S = { cat: null, run: null, task: null, ep: null, render: null, frame: 0, playing: false, timer: null,
                  autoDecor: null, key: null };

      // ── episode picker ─────────────────────────────────────────────────────
      const runSel = el("select", { onchange: () => pickRun(runSel.value) });
      const tasksBox = el("div", { class: "tasks" });
      const chips = el("div", { class: "chips" });
      const epInfo = el("div", { class: "epinfo" });
      const epCard = el("div", { class: "card col" }, el("h3", {}, "1 · Episode"),
        el("label", { class: "f" }, "Eval run", runSel), tasksBox,
        el("div", { class: "hint" }, "Eval episodes (green = success, red = fail):"), chips, epInfo);

      // ── render options ─────────────────────────────────────────────────────
      const camSel = el("select", { onchange: () => { syncHint(); } });
      const sizeSeg = ui.seg(["640x480", "960x720", "1280x720", "1080x1080"].map((s) => [s, s.replace("x", "×")]), "960x720", () => syncHint());
      const lookSeg = ui.seg([["studio", "studio"], ["sim", "sim look"]], "studio", () => syncHint());
      const pathsCb = el("input", { type: "checkbox", checked: true, onchange: () => { trailCb.disabled = !pathsCb.checked; syncHint(); } });
      const trailCb = el("input", { type: "checkbox", checked: true, onchange: () => syncHint() });
      const strideSel = el("select", { onchange: () => syncHint() },
        [1, 2, 3, 4].map((k) => el("option", { value: k }, k === 1 ? "every step (20 fps real time)" : `every ${k}th step (${20 / k} fps)`)));
      const forceCb = el("input", { type: "checkbox" });
      const hint = el("div", { class: "hint" });
      const renderBtn = el("button", { onclick: () => doRender() }, "Render");
      const stillBtn = el("button", { class: "ghost", onclick: () => doStills() }, "Preview stills");
      const cancelBtn = el("button", { class: "danger small", style: { display: "none" }, onclick: () => doCancel() }, "cancel");
      const bar = el("div"), prog = el("div", { class: "progress", style: { display: "none" } }, bar);
      const pmsg = el("div", { class: "hint" });
      const stillsBox = el("div", { class: "stills" });
      const renderCard = el("div", { class: "card col" }, el("h3", {}, "2 · Render"),
        el("div", { class: "opts" },
          el("label", { class: "f" }, "Camera", camSel),
          el("label", { class: "f" }, "Resolution", sizeSeg),
          el("label", { class: "f" }, "Look", lookSeg)),
        el("div", { class: "opts" },
          el("label", { class: "f inline" }, pathsCb, "predicted path (cyan = left arm, orange = right)"),
          el("label", { class: "f inline" }, trailCb, "fingertip trail"),
          el("label", { class: "f" }, "Steps", strideSel)),
        hint,
        el("div", { class: "row", style: { alignItems: "center" } }, renderBtn, stillBtn, cancelBtn,
          el("label", { class: "f inline" }, forceCb, "re-render even if cached")),
        prog, pmsg, stillsBox);

      // ── preview ────────────────────────────────────────────────────────────
      const big = el("img", { alt: "frame" });
      // click the frame: full-screen viewer with the full-resolution PNG of this frame (playback shows thumbnails)
      if (ui.zoom) ui.zoom.attach(big, () => {
        const r = S.render;
        if (!r) return null;
        stop();
        return { src: big.src, hiSrc: r.frame_urls[S.frame], title: `${r.task || "render"} · frame ${S.frame + 1} of ${r.frames} (full resolution)` };
      });
      const stage = el("div", { class: "stage" }, el("div", { class: "empty" }, "Pick an episode and render it. Finished renders are cached and listed on the right."));
      const scrub = el("input", { type: "range", min: 0, max: 0, value: 0, oninput: () => { const v = +scrub.value; stop(); show(v, true); } });
      const playBtn = el("button", { class: "ghost small", onclick: () => (S.playing ? stop() : play()) }, "▶ play");
      const flabel = el("span", { class: "hint mono" });
      const strip = el("div", { class: "strip" });
      const rinfo = el("div", { class: "hint" });
      const previewCard = el("div", { class: "card col" }, el("h3", {}, "3 · Preview"), stage,
        el("div", { class: "controls" }, playBtn, scrub, flabel), strip, rinfo);

      // ── export ─────────────────────────────────────────────────────────────
      const decor = ui.decorForm({ aspect: "native", width: 960 });
      const badgeCb = el("input", { type: "checkbox", checked: true });
      const badgeHint = el("span", { class: "hint" });
      const sideSeg = ui.seg([["none", "render only"], ["wrists", "+ wrist cams"], ["policy", "+ policy cams"]], "none");
      const fpsIn = el("input", { type: "number", class: "num", min: 1, max: 50, step: 1, value: 20, oninput: () => syncExportHint() });
      const holdIn = el("input", { type: "number", class: "num", min: 0, max: 10, step: 0.5, value: 1.5, oninput: () => syncExportHint() });
      const startIn = el("input", { type: "number", class: "num", min: 0, value: 0, oninput: () => syncExportHint() });
      const endIn = el("input", { type: "number", class: "num", min: 0, value: 0, oninput: () => syncExportHint() });
      const gifCb = el("input", { type: "checkbox", checked: true });
      const mp4Cb = el("input", { type: "checkbox", checked: true });
      const mbIn = el("input", { type: "number", class: "num", min: 0, max: 50, step: 0.5, value: 5 });
      const colSel = el("select", {}, [256, 128, 64].map((c) => el("option", { value: c }, `${c} colours`)));
      const ditherCb = el("input", { type: "checkbox", checked: true });
      const exHint = el("div", { class: "hint" });
      const jb = ui.jobBox();
      const exportBtn = el("button", { onclick: () => doExport() }, "Export");
      const exportCard = el("div", { class: "card col" }, el("h3", {}, "4 · Export"),
        decor.el,
        el("label", { class: "f inline" }, badgeCb, "outcome badge", badgeHint),
        el("label", { class: "f" }, "Side by side with the eval's own 256 px camera images", sideSeg),
        el("div", { class: "opts" },
          el("label", { class: "f" }, "fps", fpsIn),
          el("label", { class: "f" }, "hold end (s)", holdIn),
          el("label", { class: "f" }, "first frame", startIn),
          el("label", { class: "f" }, "last frame", endIn)),
        el("div", { class: "row", style: { gap: "6px" } },
          el("button", { class: "ghost small", onclick: () => { startIn.value = S.frame; syncExportHint(); } }, "start here"),
          el("button", { class: "ghost small", onclick: () => { endIn.value = S.frame; syncExportHint(); } }, "end here"),
          el("button", { class: "ghost small", onclick: () => { resetTrim(); syncExportHint(); } }, "whole episode")),
        el("div", { class: "opts" },
          el("label", { class: "f inline" }, gifCb, "GIF"),
          el("label", { class: "f" }, "fit GIF under MB", mbIn),
          el("label", { class: "f" }, "GIF palette", colSel),
          el("label", { class: "f inline", title: "Smooth gradients; off = ~40% smaller GIF but banding in the dark background" }, ditherCb, "dither"),
          el("label", { class: "f inline" }, mp4Cb, "MP4")),
        exHint, el("div", {}, exportBtn), jb.el);

      const cachedBox = el("div", { class: "cached" });
      const cachedInfo = el("div", { class: "hint" });
      const cachedCard = el("div", { class: "card col" },
        el("div", { class: "row", style: { justifyContent: "space-between", alignItems: "center" } },
          el("h3", { style: { margin: 0 } }, "Cached renders"),
          el("button", { class: "ghost small", onclick: () => loadCached() }, "refresh")), cachedInfo, cachedBox);

      root.append(
        el("div", { class: "row", style: { alignItems: "baseline", marginBottom: "12px" } },
          el("h2", {}, "Sim renders"),
          el("span", { class: "hint" }, "Recorded eval episodes, replayed bit-exact in the simulator and re-rendered clean at high resolution (software GL, CPU only).")),
        el("div", { class: "split" },
          el("div", { class: "col" }, epCard, renderCard, previewCard),
          el("div", { class: "col sticky" }, exportCard, cachedCard)));

      // ── logic ──────────────────────────────────────────────────────────────
      function opts() {
        return { run: S.run && S.run.name, task: S.task && S.task.task, episode: S.ep && S.ep.episode,
                 camera: camSel.value, size: sizeSeg.value(), look: lookSeg.value(), paths: pathsCb.checked,
                 trail: pathsCb.checked && trailCb.checked, stride: +strideSel.value };
      }

      function syncHint() {
        const m = S.cat && S.cat.measured;
        if (!m || !S.ep) { hint.textContent = ""; return; }
        const [w, h] = sizeSeg.value().split("x").map(Number);
        const k = +strideSel.value;
        const n = Math.ceil(S.ep.steps / k) + 1;
        const ms = m.ms_per_frame_960x720 * (w * h) / (960 * 720);
        const total = m.build_s + S.ep.steps * 2 * m.step_ms / 1000 + n * ms / 1000;
        hint.textContent = `${n} frames × ~${Math.round(ms)} ms ≈ ${fmtS(total)}. Measured: ${m.ms_per_frame_960x720} ms per frame at 960×720 `
          + `(${m.gl_ms} ms render + ${m.write_ms} ms PNG) on ${m.renderer} with ${m.threads} threads, so the machine stays usable. `
          + `The scene takes ~${Math.round(m.build_s)} s to build.`;
      }

      function syncExportHint() {
        const r = S.render;
        if (!r) { exHint.textContent = "Render an episode first."; exportBtn.disabled = true; return; }
        exportBtn.disabled = false;
        const a = Math.max(0, +startIn.value || 0), b = Math.min(r.frames - 1, endIn.value === "" ? r.frames - 1 : +endIn.value);
        const n = Math.max(1, b - a + 1), fps = Math.max(1, +fpsIn.value || 20);
        const dur = n / fps + (+holdIn.value || 0);
        const speed = (fps / r.fps_realtime);
        exHint.textContent = `${n} frames → ${dur.toFixed(1)} s at ${fps} fps (${speed === 1 ? "real time" : speed.toFixed(2) + "× real time"}). `
          + `GIF fps is capped at 50; the GIF steps down colours, then fps, then size until it fits. A moving camera (orbit) `
          + `changes every pixel, so its GIF shrinks most: MP4 keeps full quality at a fraction of the size.`;
      }

      function resetTrim() {
        const r = S.render;
        startIn.value = 0; endIn.value = r ? r.frames - 1 : 0;
        if (r) { startIn.max = endIn.max = r.frames - 1; }
      }

      function pickRun(name) {
        S.run = S.cat.runs.find((r) => r.name === name) || S.cat.runs[0];
        tasksBox.innerHTML = "";
        for (const t of S.run.tasks) {
          tasksBox.appendChild(el("button", { type: "button", class: S.task && S.task.task === t.task ? "on" : "",
            onclick: () => pickTask(t.task) }, pretty(t.task), el("small", {}, `${t.success}/${t.n}`)));
        }
        const keep = S.task && S.run.tasks.find((t) => t.task === S.task.task);
        pickTask(keep ? keep.task : S.run.tasks[0].task, S.ep ? S.ep.episode : null);
      }

      function pickTask(task, epi) {
        S.task = S.run.tasks.find((t) => t.task === task);
        [...tasksBox.children].forEach((b, i) => b.classList.toggle("on", S.run.tasks[i].task === task));
        chips.innerHTML = "";
        for (const e of S.task.episodes) {
          chips.appendChild(el("div", { class: `chip ${e.success ? "ok" : "bad"}`, title: `seed ${e.seed} · ${e.success ? "success" : e.termination} at step ${e.steps}`,
            onclick: () => pickEp(e.episode) }, String(e.episode)));
        }
        const want = S.task.episodes.find((e) => e.episode === epi) || S.task.episodes.find((e) => e.success) || S.task.episodes[0];
        pickEp(want.episode);
      }

      function pickEp(i) {
        S.ep = S.task.episodes.find((e) => e.episode === i);
        [...chips.children].forEach((c, k) => c.classList.toggle("sel", S.task.episodes[k].episode === i));
        const e = S.ep;
        epInfo.innerHTML = "";
        epInfo.append(
          el("div", { class: "kv" },
            el("b", {}, "task"), el("span", {}, `${pretty(e.task)} (${S.run.name})`),
            el("b", {}, "episode"), el("span", {}, `${e.episode}`),
            el("b", {}, "seed"), el("span", { class: "mono" }, String(e.seed)),
            el("b", {}, "outcome"), el("span", {}, el("span", { class: `pill ${e.success ? "ok" : "bad"}` }, e.success ? "SUCCESS" : "FAIL"),
              ` ${e.success ? "" : (e.termination === "budget" ? "out of time" : e.termination)} at step ${e.steps} (${(e.steps / 20).toFixed(2)} s)`),
            el("b", {}, "policy"), el("span", {}, `${S.run.label} (${S.run.policy})`)),
          e.video ? el("div", { class: "col", style: { gap: "4px" } },
            (() => { const w = el("div", {}, el("video", { src: e.video, controls: true, muted: true, loop: true, playsinline: true, preload: "metadata" }));
                     if (ui.zoom) ui.zoom.button(w, { src: e.video, kind: "video", title: "the eval's own recording" }); return w; })(),
            el("span", { class: "hint" }, "the eval's own recording (256 px tiles)")) : null);
        syncHint();
      }

      function setProgress(on, frac, msg, bad) {
        prog.style.display = on ? "" : "none";
        if (frac != null) bar.style.width = `${Math.max(2, frac * 100)}%`;
        if (msg != null) { pmsg.textContent = msg; pmsg.className = bad ? "hint bad" : "hint"; }
      }

      async function doRender() {
        if (!S.ep) return;
        const body = Object.assign(opts(), { force: forceCb.checked });
        renderBtn.disabled = stillBtn.disabled = true;
        setProgress(true, 0.01, "starting…");
        try {
          const r = await api.post("/api/sim/render", body);
          S.key = r.key;
          if (r.cached) { setProgress(false, 1, `cached render (${r.cached.frames} frames, made ${r.cached.created}); tick "re-render" to make it again`); showRender(r.cached); return; }
          cancelBtn.style.display = "";
          Studio.refreshJobs();
          const res = await pollJob(r.job, (j) => setProgress(true, j.progress, j.message));
          setProgress(false, 1, `done: ${res.render.frames} frames, ${res.render.timing.ms_per_frame} ms/frame, ${fmtS(res.render.timing.wall_s)} in all`);
          showRender(res.render);
          loadCached();
        } catch (e) {
          setProgress(false, null, e.message, true); ui.toast(e.message, "bad");
        } finally {
          renderBtn.disabled = stillBtn.disabled = false; cancelBtn.style.display = "none";
        }
      }

      async function doStills() {
        if (!S.ep) return;
        renderBtn.disabled = stillBtn.disabled = true;
        setProgress(true, 0.01, "starting…");
        try {
          const { job } = await api.post("/api/sim/stills", opts());
          const res = await pollJob(job, (j) => setProgress(true, j.progress, j.message));
          setProgress(false, 1, `stills at steps ${res.steps.join(", ")} (start, first grasp, end) · ${res.timing.ms_per_frame} ms/frame · ${res.verdict}`);
          stillsBox.innerHTML = "";
          res.stills.forEach((u) => stillsBox.appendChild(el("img", { src: `${u}&t=${Date.now()}`,
            class: "zoomable", onclick: () => ui.zoom.open({ src: `${u}&t=${Date.now()}`, title: "still (full resolution)" }) })));
        } catch (e) {
          setProgress(false, null, e.message, true); ui.toast(e.message, "bad");
        } finally { renderBtn.disabled = stillBtn.disabled = false; }
      }

      async function doCancel() {
        if (S.key) await api.post("/api/sim/cancel", { key: S.key });
      }

      function syncPickers(r) {  // a cached render was opened: show its episode and its render options
        if (!S.cat) return;
        if (!S.run || S.run.name !== r.run) {
          if (!S.cat.runs.find((x) => x.name === r.run)) return;
          runSel.value = r.run;
          S.task = null; S.ep = null;
          pickRun(r.run);
        }
        if (!S.task || S.task.task !== r.task || !S.ep || S.ep.episode !== r.episode) {
          if (S.run.tasks.find((t) => t.task === r.task)) pickTask(r.task, r.episode);
        }
        camSel.value = r.camera;
        sizeSeg.set((r.size || [960, 720]).join("x"));
        if (r.look) lookSeg.set(r.look);
        pathsCb.checked = !!r.paths; trailCb.checked = !!r.trail; trailCb.disabled = !r.paths;
        strideSel.value = String(r.stride || 1);
        syncHint();
      }

      function showRender(r) {
        stop();
        syncPickers(r);
        S.render = r;
        S.frame = 0;
        stage.innerHTML = "";
        stage.appendChild(big);
        scrub.max = r.frames - 1; scrub.value = 0;
        strip.innerHTML = "";
        const k = Math.max(1, (r.frames - 1) / 11);
        for (let j = 0; j < 12 && j < r.frames; j++) {
          const i = Math.min(r.frames - 1, Math.round(j * k));
          strip.appendChild(el("img", { src: r.thumb_urls[i], dataset: { i }, onclick: () => { stop(); show(i, true); } }));
        }
        r.thumb_urls.forEach((u) => { const im = new Image(); im.src = u; });  // preload for playback
        const exact = r.bit_exact;
        rinfo.innerHTML = "";
        rinfo.append(
          el("span", { class: `pill ${exact ? "ok" : "bad"}` }, exact ? "bit-exact replay" : "replay diverged"), " ",
          el("span", { class: "verdict" }, `${r.verdict}; max hand deviation from the recording ${(+r.max_hand_dev_mm).toFixed(4)} mm. `),
          `${r.task} episode ${r.episode} (seed ${r.seed}) · ${r.camera} · ${r.size.join("×")} · ${r.look} look · `
          + `${r.frames} frames · ${r.timing.ms_per_frame} ms/frame (${r.timing.gl_ms_mean} render + ${r.timing.write_ms_mean} write) · `
          + `${ui.fmtBytes(r.bytes)} on disk`
          + (r.camera_track && r.camera_track.note ? ` · camera: ${r.camera_track.note}` : ""));
        fpsIn.value = r.fps_realtime;
        resetTrim();
        badgeHint.textContent = `(${r.outcome})`;
        const sideBtns = sideSeg.querySelectorAll("button");
        sideBtns.forEach((b) => { if (b.dataset.v !== "none") b.disabled = !r.has_video; });
        if (!r.has_video) sideSeg.set("none");
        autoDecor(r);
        show(0, true);
        syncExportHint();
      }

      function autoDecor(r) {
        const cur = decor.value();
        const run = S.cat.runs.find((x) => x.name === r.run);
        const label = run ? run.label : r.run;
        const d = {
          title: `My robot policy: ${pretty(r.task).toLowerCase()}`,
          caption: `${label.replace("nano VLA, ", "Behaviour cloning, ")}. Eval episode ${r.episode}, replayed bit-exact from its recorded actions.`
            + (r.paths ? " Cyan / orange: the next actions each arm executes." : ""),
        };
        const untouched = !S.autoDecor || (cur.title === S.autoDecor.title && cur.caption === S.autoDecor.caption) || (!cur.title && !cur.caption);
        if (untouched) { decor.set(d); S.autoDecor = d; }
      }

      function show(i, hiRes) {
        const r = S.render;
        if (!r) return;
        S.frame = Math.max(0, Math.min(r.frames - 1, i));
        big.src = hiRes ? r.frame_urls[S.frame] : r.thumb_urls[S.frame];
        scrub.value = S.frame;
        const st = r.frame_steps[S.frame];
        const att = (r.grasp_attempts || []).filter((a) => a.t === st).map((a) => a.arm).join("+");
        flabel.textContent = `frame ${S.frame}/${r.frames - 1} · step ${st} · ${(st / 20).toFixed(2)} s${att ? ` · ${att} grasp` : ""}`;
        [...strip.children].forEach((im) => im.classList.toggle("on", +im.dataset.i === S.frame));
      }

      function play() {
        const r = S.render;
        if (!r) return;
        S.playing = true; playBtn.textContent = "❚❚ pause";
        if (S.frame >= r.frames - 1) S.frame = 0;
        const tick = () => {
          if (!S.playing) return;
          show(S.frame, false);
          if (S.frame >= r.frames - 1) { stop(); show(S.frame, true); return; }
          S.frame += 1;
          S.timer = setTimeout(tick, 1000 / Math.max(1, +fpsIn.value || r.fps_realtime));
        };
        tick();
      }

      function stop() {
        const was = S.playing;
        S.playing = false; playBtn.textContent = "▶ play";
        clearTimeout(S.timer);
        if (was && S.render) show(S.frame, true);  // swap the playback thumb for the full frame
      }

      async function doExport() {
        const r = S.render;
        if (!r) return;
        const fmt = [gifCb.checked && "gif", mp4Cb.checked && "mp4"].filter(Boolean);
        if (!fmt.length) { ui.toast("Pick GIF and/or MP4", "bad"); return; }
        exportBtn.disabled = true;
        try {
          await jb.run("/api/sim/export", { id: r.id, fmt, fps: +fpsIn.value, hold_s: +holdIn.value, start: +startIn.value,
            end: endIn.value === "" ? -1 : +endIn.value, max_mb: +mbIn.value, colors: +colSel.value, dither: ditherCb.checked,
            badge: badgeCb.checked, side: sideSeg.value(), decor: decor.value() });
        } catch (e) { /* jobBox shows it */ } finally { exportBtn.disabled = false; }
      }

      async function loadCached() {
        try {
          const { renders, running, dir } = await api.get("/api/sim/renders");
          cachedInfo.textContent = `${renders.length} cached in ${dir}` + (Object.keys(running).length ? ` · ${Object.keys(running).length} rendering` : "");
          cachedBox.innerHTML = "";
          if (!renders.length) cachedBox.appendChild(el("p", { class: "muted small" }, "None yet."));
          for (const c of renders) {
            cachedBox.appendChild(el("div", { class: `thumb ${S.render && S.render.id === c.id ? "sel" : ""}`, title: c.id,
              onclick: async () => { try { showRender(await api.get(`/api/sim/render?id=${encodeURIComponent(c.id)}`)); loadCached(); } catch (e) { ui.toast(e.message, "bad"); } } },
              el("img", { src: c.poster || c.thumb, loading: "lazy" }),
              el("div", { class: "cap" },
                el("span", {}, el("span", { class: `pill ${c.outcome === "SUCCESS" ? "ok" : "bad"}` }, c.outcome === "SUCCESS" ? "ok" : "fail"), ` ${c.task} e${c.episode}`),
                el("span", { class: "hint" }, `${c.run} · ${c.camera} · ${(c.size || []).join("×")}${c.paths ? " · paths" : ""}${c.stride > 1 ? ` · /${c.stride}` : ""}`),
                el("button", { class: "danger small", onclick: async (ev) => {
                  ev.stopPropagation();
                  if (!confirm(`Delete the cached render ${c.id}?`)) return;
                  await api.post("/api/sim/delete", { id: c.id }); loadCached();
                } }, "delete"))));
          }
        } catch (e) { cachedInfo.textContent = e.message; }
      }
      this._loadCached = loadCached;

      (async () => {
        try {
          S.cat = await api.get("/api/sim/catalog");
        } catch (e) { epCard.appendChild(el("div", { class: "bad" }, e.message)); return; }
        if (!S.cat.sim_ok) epCard.appendChild(el("div", { class: "card bad" }, `No simulator venv at ${S.cat.sim_python}: rendering is unavailable.`));
        camSel.append(...S.cat.cameras.map(([v, l]) => el("option", { value: v }, l)));
        if (!S.cat.runs.length) { epCard.appendChild(el("p", { class: "muted" }, "No recorded eval runs found under ~/data/learnrl/vla_eval/.")); return; }
        runSel.append(...S.cat.runs.map((r) => el("option", { value: r.name },
          `${r.name} · ${r.label} · ${r.success}/${r.n} success (${Math.round(100 * r.success / r.n)}%)`)));
        const best = S.cat.runs.find((r) => r.name.endsWith("3M")) || S.cat.runs[0];
        runSel.value = best.name;
        pickRun(best.name);
        syncExportHint();
        loadCached();
      })();
    },
    onShow() { this._loadCached && this._loadCached(); },
  });
})();
