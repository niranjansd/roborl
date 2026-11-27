/* Episode viewer: overview grid, episode page (video + synced charts), compare page. Vanilla JS + uPlot.
   Served by vla/viewer/browse.py; every page is index.html, routed on location.pathname. */
'use strict';

const FPS = 20;                       // env steps per second = video frames per second
const COL = {
  left: '#257de0', right: '#f47230',  // arms (same everywhere)
  runs: ['#6a4ce2', '#00b894'],       // compare: run A, run B
  lane: '#5b6b82',                    // sub-goal lanes on the single-episode page
  events: ['#00b894', '#f2a600', '#ee7fac'],
  ink: '#191919', ink2: '#4d4d4d', grid: '#ececef', tick: '#dcdde2',
};
const ARMS = [{i: 0, name: 'Left', color: COL.left}, {i: 1, name: 'Right', color: COL.right}];
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const TERM = {
  success: 'reached the goal',
  budget: 'ran out of time (the task budget elapsed)',
  fail: 'the environment ended the episode (failure condition)',
  unhealthy: 'the simulation cut the episode short (truncated)',
};
const SCORES = [
  ['score', 'Episode score (official formula)'], ['outcome', 'Outcome part (success + progress)'],
  ['safety', 'Safety (collisions, slips)'], ['efficiency', 'Efficiency (time, path length)'],
  ['coordination', 'Coordination of the two arms'],
];
const METRICS = [
  ['success', 'Success (1 = goal reached)'], ['tp', 'Task progress: share of sub-goals reached'],
  ['ct', 'Completion time (s)'], ['cpl', 'Hand path length (m)'], ['opl', 'Hand rotation path length (rad)'],
  ['jpl', 'Joint path length (rad)'], ['scc', 'Self-collisions (count)'], ['ecc', 'Collisions with the scene (count)'],
  ['sc', 'Slips: object slid out of a grasp (count)'], ['mjj', 'Mean joint jerk (lower = smoother)'],
  ['mcj', 'Mean hand jerk (lower = smoother)'], ['bavd', 'Arm speed mismatch between hands'],
  ['bgvd', 'Gripper height mismatch between hands'],
];

// ── helpers ──────────────────────────────────────────────────────────────────
const $ = (sel, el = document) => el.querySelector(sel);
const enc = encodeURIComponent;

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'style') el.style.cssText = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
const clean = o => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined));

function fmt(v, d = 2) {
  if (v == null || Number.isNaN(v)) return '–';
  if (Math.abs(v) < 0.5 * 10 ** -d) return '0';
  if (Math.abs(v) >= 1000) return v.toFixed(0);
  return v.toFixed(d);
}
const pct = x => (x == null ? '–' : `${Math.round(100 * x)}%`);
const secs = steps => (steps == null ? '–' : (steps / FPS).toFixed(2));
const stagesHit = e => (e.tp == null ? null : Math.round(e.tp * e.stage_count));

async function api(path) {
  const r = await fetch(path);
  let j;
  try { j = await r.json(); } catch { throw new Error(`${path}: ${r.status} ${r.statusText}`); }
  if (!r.ok) throw new Error(j.error || `${path}: ${r.status}`);
  return j;
}
const epAPI = (run, fam, seed, rep) => `/api/episode/${enc(run)}/${enc(fam)}/${seed}${rep ? `?repeat=${rep}` : ''}`;
const epURL = (run, fam, seed, rep) => `/episode?run=${enc(run)}&task=${enc(fam)}&seed=${seed}${rep ? `&repeat=${rep}` : ''}`;
const cmpURL = (a, b, fam, seed, rep) =>
  `/compare?a=${enc(a)}&b=${enc(b)}&task=${enc(fam)}&seed=${seed}${rep ? `&repeat=${rep}` : ''}`;
const fileURL = (run, path) => `/files/${enc(run)}/${path.split('/').map(enc).join('/')}`;

function badge(success, termination) {
  if (success == null) return h('span', {class: 'badge none'}, '– no episode');
  return success ? h('span', {class: 'badge ok'}, '✓ SUCCESS')
    : h('span', {class: 'badge fail'}, '✗ FAIL', termination ? ` · ${termination}` : '');
}
const errBox = err => h('div', {class: 'err-box'}, String(err.message || err));

// ── overview ─────────────────────────────────────────────────────────────────
async function overviewPage() {
  document.title = 'Episode Viewer';
  const data = await api('/api/runs');
  const app = $('#app');
  const runs = data.runs.slice().sort((a, b) =>
    (b.status?.utc || '').localeCompare(a.status?.utc || '') || a.name.localeCompare(b.name));
  app.replaceChildren(
    h('header', {class: 'top'},
      h('div', {class: 'crumbs'}, h('b', {}, 'Evaluation episodes')),
      h('span', {class: 'muted'}, `${runs.length} run(s) in ${data.root}`),
      h('span', {class: 'spacer'}),
      h('span', {class: 'muted'}, data.reference_n
        ? `π0.5 reference: ${data.reference_n} episodes (metrics only)` : 'no π0.5 reference file')),
    overviewLegend());
  if (!runs.length) {
    app.append(h('p', {}, 'No runs yet. Download one with ', h('code', {}, 'python vla/viewer/browse.py sync <run>'), '.'));
  }
  const names = runs.map(r => r.name);
  for (const r of runs) {
    const sec = h('section', {class: 'run', id: `run-${r.name}`}, h('p', {class: 'muted'}, `Loading ${r.name}…`));
    app.append(sec);
    api(`/api/run/${enc(r.name)}`).then(d => renderRun(sec, d, names)).catch(err => sec.replaceChildren(errBox(err)));
  }
  if (location.hash) {
    setTimeout(() => document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView(), 400);
  }
}

function overviewLegend() {
  const demoCell = (cls, lbl, fill) => h('span', {class: `cell ${cls}`, style: 'display:inline-block'},
    h('span', {class: 'fill', style: `height:${fill}%`}), h('span', {class: 'lbl'}, lbl));
  return h('div', {class: 'legend-box'},
    h('span', {class: 'item'}, demoCell('ok', '✓', 100), 'success'),
    h('span', {class: 'item'}, demoCell('fail', '2/4', 50), 'failure; label and fill = sub-goals reached'),
    h('span', {class: 'item'}, h('span', {class: 'refcell ok', style: 'width:22px'}),
      h('span', {class: 'refcell fail', style: 'width:22px'}),
      h('span', {class: 'refcell none', style: 'width:22px'}),
      'π0.5 on the same seed (thin row under each task): success, failure, no episode'),
    h('span', {class: 'item'}, h('span', {class: 'cell novideo', style: 'display:inline-block;width:22px;height:22px'}),
      'dashed = no video'),
    h('span', {class: 'item muted'}, 'Click a cell to open the episode; hover for details.'));
}

function renderRun(sec, d, names) {
  const eps = d.episodes;
  const st = d.status || {};
  const refs = eps.filter(e => e.ref);
  const stWord = st.status || 'no status';
  const facts = [
    ['policy', d.policy || '?'],
    d.ckpt && ['checkpoint', d.ckpt],
    ['replan', d.replan ? `every ${d.replan} steps` : '?'],
    ['episodes', `${d.n} (${d.recorded} recorded, ${d.videos} videos)`],
    ['success', `${d.k}/${d.n} (${pct(d.n ? d.k / d.n : null)})`],
    ['π0.5 on the same seeds', refs.length ? `${refs.filter(e => e.ref.success).length}/${refs.length}` : 'none'],
    d.score != null && ['official score', fmt(d.score, 3)],
  ].filter(Boolean);
  const modeSel = h('select', {'aria-label': 'what a click opens'},
    h('option', {value: ''}, 'the episode'),
    names.filter(n => n !== d.name).map(n => h('option', {value: n}, `compare with ${n}`)));
  const grid = runGrid(d);
  modeSel.addEventListener('change', () => {
    for (const a of grid.querySelectorAll('a.cell')) {
      const {fam, seed, rep} = a.dataset;
      a.href = modeSel.value ? cmpURL(d.name, modeSel.value, fam, +seed, +rep) : epURL(d.name, fam, +seed, +rep);
    }
  });
  sec.replaceChildren(
    h('div', {class: 'run-head'}, h('h2', {}, d.name),
      h('span', {class: 'chip'}, stWord, d.partial ? ' (partial)' : ''),
      st.utc && h('span', {class: 'muted'}, st.utc.replace('T', ' ').replace('Z', ' UTC'))),
    h('div', {class: 'facts'}, facts.map(([k, v]) => h('span', {}, `${k}: `, h('b', {}, v)))),
    h('div', {class: 'run-tools'}, h('span', {}, 'Click opens ', modeSel),
      d.logs.length > 0 && h('span', {}, 'logs: ', d.logs.map((l, i) => [i ? ' · ' : '', h('a', {href: fileURL(d.name, `logs/${l}`), target: '_blank'}, l)]))),
    h('div', {class: 'grid-wrap'}, grid));
}

function runGrid(d) {
  const eps = d.episodes;
  const off = e => e.seed % 100000;  // eval seeds are 100000 * (task number) + 0..N-1
  const colKey = e => `${off(e)}:${e.repeat}`;
  const cols = [...new Set(eps.map(colKey))].sort((a, b) => {
    const [x1, r1] = a.split(':').map(Number), [x2, r2] = b.split(':').map(Number);
    return x1 - x2 || r1 - r2;
  });
  const thead = h('thead', {}, h('tr', {},
    h('th', {style: 'text-align:left;padding-left:12px'}, 'Task'),
    h('th', {class: 'sumh'}, 'ours'), h('th', {class: 'sumh'}, 'π0.5'), h('th', {class: 'sumh'}, 'sub-goals'),
    h('th', {class: 'rowlabel'}, ''),
    cols.map(c => {
      const [x, r] = c.split(':');
      return h('th', {title: 'seed offset within the task'}, r === '0' ? x : `${x}r${r}`);
    })));
  const tbody = h('tbody');
  for (const t of d.tasks) {
    const te = new Map(eps.filter(e => e.family === t.family).map(e => [colKey(e), e]));
    const refN = t.ref_n;
    tbody.append(
      h('tr', {},
        h('th', {class: 'task', rowspan: 2}, t.family,
          h('span', {class: 'sub'}, `${t.stages.length} sub-goals`,
            t.contact_sheet ? [' · ', h('a', {href: fileURL(d.name, t.contact_sheet), target: '_blank'}, 'contact sheet')] : '')),
        h('td', {class: 'sum', rowspan: 2}, h('b', {}, `${t.k}/${t.n}`), h('span', {class: 'pct'}, pct(t.n ? t.k / t.n : null))),
        h('td', {class: 'sum', rowspan: 2, title: 'π0.5 successes / π0.5 episodes on these seeds (the reference file lacks some seeds)'},
          refN ? `${t.ref_k}/${refN}` : '–',
          h('span', {class: 'pct'}, refN ? pct(t.ref_k / refN) : '', t.n > refN ? ` · ${t.n - refN} missing` : '')),
        h('td', {class: 'sum', rowspan: 2}, pct(t.mean_tp), h('span', {class: 'pct'}, 'mean')),
        h('td', {class: 'c rowlabel'}, 'ours'),
        cols.map(c => h('td', {class: 'c'}, te.has(c) ? gridCell(d.name, te.get(c)) : ''))),
      h('tr', {class: 'refrow'},
        h('td', {class: 'c rowlabel'}, 'π0.5'),
        cols.map(c => {
          const e = te.get(c);
          if (!e) return h('td', {class: 'c'});
          const r = e.ref;
          const tip = r ? `π0.5, seed ${e.seed}: ${r.success ? 'SUCCESS' : `FAIL (${r.termination})`}, ${r.steps} steps, ` +
            `sub-goals ${Math.round((r.tp ?? 0) * e.stage_count)}/${e.stage_count}` : `π0.5: no episode on seed ${e.seed}`;
          return h('td', {class: 'c'}, h('span', {class: `refcell ${r ? (r.success ? 'ok' : 'fail') : 'none'}`, title: tip}));
        })));
  }
  return h('table', {class: 'grid'}, thead, tbody);
}

function gridCell(run, e) {
  const J = e.stage_count, k = stagesHit(e);
  const r = e.ref;
  const tip = [
    `${e.family}, seed ${e.seed}${e.repeat ? ` (repeat ${e.repeat})` : ''}`,
    `ours: ${e.success ? 'SUCCESS' : `FAIL (${e.termination})`}, ${e.steps} steps (${secs(e.steps)} s), sub-goals ${k ?? '?'}/${J}`,
    r ? `π0.5: ${r.success ? 'SUCCESS' : `FAIL (${r.termination})`}, ${r.steps} steps (${secs(r.steps)} s), sub-goals ${Math.round((r.tp ?? 0) * J)}/${J}`
      : 'π0.5: no episode on this seed',
    e.video ? '' : 'no video',
  ].filter(Boolean).join('\n');
  return h('a', {
    class: `cell ${e.success ? 'ok' : 'fail'}${e.video ? '' : ' novideo'}`, href: epURL(run, e.family, e.seed, e.repeat),
    title: tip, 'data-fam': e.family, 'data-seed': e.seed, 'data-rep': e.repeat,
  }, h('span', {class: 'fill', style: `height:${100 * (e.tp ?? 0)}%`}),
  h('span', {class: 'lbl'}, e.success ? '✓' : `${k ?? '?'}/${J}`));
}

// ── episode page ─────────────────────────────────────────────────────────────
async function episodePage(q) {
  const run = q.get('run'), task = q.get('task'), seed = +q.get('seed'), rep = +(q.get('repeat') || 0);
  const [d, names] = await Promise.all([api(epAPI(run, task, seed, rep)), api('/api/names')]);
  const e = d.episode, s = d.series;
  document.title = `${task} ${seed} · ${run}`;
  const nb = d.neighbours;
  const nav = {
    prev: nb.prev && epURL(run, nb.prev.family, nb.prev.seed, nb.prev.repeat),
    next: nb.next && epURL(run, nb.next.family, nb.next.seed, nb.next.repeat),
  };
  const cmpSel = h('select', {'aria-label': 'compare with another run'},
    h('option', {value: ''}, 'Compare with run…'),
    names.runs.filter(n => n !== run).map(n => h('option', {value: n}, n)));
  cmpSel.addEventListener('change', () => { if (cmpSel.value) location.href = cmpURL(run, cmpSel.value, task, seed, rep); });
  const app = $('#app');
  app.replaceChildren(
    h('header', {class: 'top'},
      h('div', {class: 'crumbs'}, h('a', {href: '/'}, 'Overview'), ' › ', h('a', {href: `/#run-${run}`}, run), ' › ',
        h('b', {}, `${task} · seed ${seed}`)),
      h('span', {class: 'spacer'}),
      h('div', {class: 'nav'},
        h('a', {class: 'btn', href: nav.prev || '#', 'aria-disabled': !nav.prev && 'true', title: 'previous episode (p)'}, '◀ prev episode'),
        h('a', {class: 'btn', href: nav.next || '#', 'aria-disabled': !nav.next && 'true', title: 'next episode (n)'}, 'next episode ▶'),
        cmpSel)),
    h('div', {class: 'ep-title'}, h('h1', {}, task, ' ', h('span', {class: 'seed'}, `seed ${seed}`)),
      badge(e.success), h('span', {class: 'muted'}, TERM[e.termination] || e.termination || '')),
    h('div', {class: 'info-row'}, episodeCard('This run', run, e, d.server_cameras), refCard(e)));
  const track = {run, ep: e, s, color: null, tag: '', cams: d.server_cameras};
  const stagesEl = h('div');
  app.append(stagesEl);
  const clock = buildPlayer(app, [track], false);
  stagesEl.append(stageChips(d.stages, [track], clock));
  app.append(howTo(e, false));
  buildCharts(app, [track], d.stages, clock, false);
  app.append(h('h2', {style: 'font-size:16px;margin:26px 0 0'}, 'Official metrics'),
    metricsTable([{label: run, ep: e}, {label: 'π0.5, same seed', ep: e.ref}]));
  bindKeys(clock, nav);
}

function episodeCard(title, run, e, serverCams) {
  const J = e.stage_count, k = stagesHit(e);
  const se = e.score_ep || {};
  const rows = [
    ['result', [badge(e.success, e.success ? null : e.termination)]],
    ['steps', `${e.steps ?? '–'}${e.budget_steps ? ` of ${e.budget_steps} allowed` : ''} (${secs(e.steps)} s)`],
    ['sub-goals', `${k ?? '?'} of ${J} reached (task progress ${pct(e.tp)})`],
    ['episode score', `${fmt(e.score, 3)}  (outcome ${fmt(se.outcome)}, safety ${fmt(se.safety)}, efficiency ${fmt(se.efficiency)}, coordination ${fmt(se.coordination)})`],
    ['policy calls', e.policy_calls != null
      ? `${e.policy_calls}; a new action chunk every ${e.n_exec ?? '?'} steps (${secs(e.n_exec)} s)` : '–'],
    serverCams && ['policy sees', serverCams.join(', ')],
    e.recording_ok === false && ['recording', 'arrays do not reproduce the official metrics (see rollout log)'],
  ].filter(Boolean);
  return h('div', {class: 'card'}, h('h3', {}, title, run ? ` · ${run}` : ''),
    h('dl', {class: 'kv'}, rows.map(([k2, v]) => [h('dt', {}, k2), h('dd', {}, v)])));
}

function refCard(e) {
  const r = e.ref, J = e.stage_count;
  if (!r) {
    return h('div', {class: 'card'}, h('h3', {}, 'π0.5 (released solution) on this seed'),
      h('p', {class: 'muted', style: 'margin:0'}, 'No π0.5 episode on this seed in the reference file.'));
  }
  const se = r.score_ep || {};
  return h('div', {class: 'card'}, h('h3', {}, 'π0.5 (released solution) on this seed: same scene, metrics only'),
    h('dl', {class: 'kv'},
      h('dt', {}, 'result'), h('dd', {}, badge(r.success, r.success ? null : r.termination)),
      h('dt', {}, 'steps'), h('dd', {}, `${r.steps} (${secs(r.steps)} s)`),
      h('dt', {}, 'sub-goals'), h('dd', {}, `${Math.round((r.tp ?? 0) * J)} of ${J} reached (task progress ${pct(r.tp)})`),
      h('dt', {}, 'episode score'), h('dd', {}, `${fmt(r.score, 3)}  (outcome ${fmt(se.outcome)}, safety ${fmt(se.safety)}, efficiency ${fmt(se.efficiency)}, coordination ${fmt(se.coordination)})`),
      h('dt', {}, 'policy calls'), h('dd', {}, r.policy_calls ?? '–')));
}

function stageChips(stages, tracks, clock) {
  const J = Math.max(stages.length, ...tracks.map(t => (t.s.stage_first || []).length));
  const items = [];
  for (let j = 0; j < J; j++) {
    const name = stages[j] || `stage ${j + 1}`;
    const hits = tracks.map(t => (t.s.stage_first || [])[j]);
    const any = hits.some(f => f != null);
    const when = tracks.map((t, k) => {
      const f = hits[k];
      const txt = f == null ? 'not reached' : `${(f / FPS).toFixed(2)} s`;
      return tracks.length > 1 ? `${t.tag}${txt}` : (f == null ? '' : txt);
    }).filter(Boolean).join(' · ');
    const first = hits.filter(f => f != null).sort((a, b) => a - b)[0];
    items.push(h('li', {
      class: any ? 'hit' : 'miss', title: any ? 'click to jump to the first time it was reached' : '',
      onclick: any ? () => clock.seek(first) : null,
    }, any ? '✓ ' : '○ ', `${j + 1}. ${name}`, when && h('span', {class: 't'}, when)));
  }
  return h('div', {}, h('div', {class: 'muted', style: 'font-size:12.5px'}, 'Sub-goals of this task (the evaluator\'s stages), in order:'),
    h('ul', {class: 'stages'}, items));
}

function howTo(e, compare) {
  const nx = e.n_exec || 8;
  const li = (...k) => h('li', {}, ...k);
  return h('details', {class: 'howto', open: true}, h('summary', {}, 'How to read this page'),
    h('ul', {},
      li(h('b', {}, 'Video: '), 'the cameras side by side under a caption (task, outcome, step). The policy sees only the cameras listed under "policy sees"; the others are for you. One frame = one env step = 50 ms; the caption\'s step counter matches the charts. The last frame is held for 1 s at the end of the file.'),
      li(h('b', {}, 'Time axis: '), 'every chart shares one axis in seconds. The black line is the current video frame. Click a chart to jump there, drag across it to zoom all charts, double-click to zoom out.'),
      li(h('b', {}, 'Grey ticks '), `along the top of each chart mark policy calls: the model predicts a chunk of future actions, the robot executes the first ${nx} (${secs(nx)} s), then the model is asked again from the new camera images. A jump in the action-size plot right at a tick means the new chunk disagrees with the old one.`),
      li(h('b', {}, 'Sub-goals: '), 'each lane fills when the evaluator first sees that stage reached, and stays filled. Task progress = filled lanes / lanes; it is the k/J label on the overview and part of the score even when the episode fails.'),
      li(h('b', {}, 'Gripper: '), 'dashed = what the policy commanded (open or closed; its output is cut at 0.5), solid = how far the fingers actually closed. Solid stopping short of "closed" while the command says closed = the fingers are blocked by an object, i.e. holding something. ',
        h('b', {}, 'A command that flips open/closed many times = the policy can\'t decide'), ' (often averaging two behaviours it saw in training); the flip count is in the chart title.'),
      li(h('b', {}, 'Hand position: '), 'how far each hand has moved since the first frame, in cm: x forward (away from the robot), y toward the robot\'s left, z up. Lifting shows as z rising; a flat line = that arm is not moving. The arms settle from their spawn pose in the first few steps, so small changes appear even with zero actions.'),
      li(h('b', {}, 'Action size: '), 'how far the policy told each hand to move (mm) and turn (degrees) at each 50 ms step. Long stretches near zero = the policy froze; spikes = jerky motion, which the smoothness metrics (jerk) penalise.'),
      li(h('b', {}, 'Collisions and slips: '), 'running counts from the official metrics; a slip = an object slid out of a grasp.'),
      li(h('b', {}, 'π0.5: '), compare
        ? 'the released solution\'s result on the identical scene (same seed), as a reference; metrics only, no video.'
        : 'the released solution\'s result on the identical scene (same seed); metrics only, no video. If π0.5 succeeded where we failed, the scene was solvable.'),
      compare && li(h('b', {}, 'Colours: '), 'one colour per run (A violet, B green) in every chart; arm = chart column (left arm on the left, right arm on the right).'),
      !compare && li(h('b', {}, 'Colours: '), 'left arm blue, right arm orange, in every chart.')));
}

function metricsTable(cols) {
  const val = (c, group, k) => (c.ep ? (group === 's' ? (c.ep.score_ep || {})[k] : (c.ep.metrics || {})[k]) : null);
  const head = h('tr', {}, h('th', {}, 'metric'), h('th', {}, ''),
    cols.map(c => h('th', {style: 'text-align:right'}, c.color ? h('span', {class: 'swatch', style: `background:${c.color}`}) : '', c.label)));
  const rows = [];
  rows.push(h('tr', {class: 'sep'}, h('td', {colspan: 2 + cols.length}, 'Score (0 to 1, higher is better)')));
  for (const [k, desc] of SCORES) {
    rows.push(h('tr', {}, h('td', {}, h('code', {}, k)), h('td', {}, desc), cols.map(c => h('td', {class: 'num'}, fmt(val(c, 's', k), 3)))));
  }
  rows.push(h('tr', {class: 'sep'}, h('td', {colspan: 2 + cols.length}, 'Raw episode metrics')));
  for (const [k, desc] of METRICS) {
    rows.push(h('tr', {}, h('td', {}, h('code', {}, k)), h('td', {}, desc), cols.map(c => h('td', {class: 'num'}, fmt(val(c, 'm', k), 3)))));
  }
  return h('table', {class: 'metrics'}, h('thead', {}, head), h('tbody', {}, rows));
}

// ── compare page ─────────────────────────────────────────────────────────────
async function comparePage(q) {
  const a = q.get('a'), b = q.get('b'), task = q.get('task'), seed = +q.get('seed'), rep = +(q.get('repeat') || 0);
  const names = (await api('/api/names')).runs;
  const load = r => (r ? api(epAPI(r, task, seed, rep)).catch(err => ({error: err.message, run: r})) : null);
  const ds = await Promise.all([load(a), load(b)]);
  document.title = `Compare ${task} ${seed}`;
  const sel = (cur, which) => {
    const s = h('select', {'aria-label': `run ${which}`}, names.map(n => h('option', {value: n, selected: n === cur}, n)));
    s.addEventListener('change', () => {
      const [na, nb] = which === 'A' ? [s.value, b] : [a, s.value];
      location.href = cmpURL(na, nb, task, seed, rep);
    });
    return s;
  };
  const app = $('#app');
  app.replaceChildren(
    h('header', {class: 'top'},
      h('div', {class: 'crumbs'}, h('a', {href: '/'}, 'Overview'), ' › compare › ', h('b', {}, `${task} · seed ${seed}`)),
      h('span', {class: 'spacer'}),
      h('div', {class: 'nav'},
        h('span', {class: 'swatch', style: `background:${COL.runs[0]}`}), 'A', sel(a, 'A'),
        h('button', {onclick: () => { location.href = cmpURL(b, a, task, seed, rep); }, title: 'swap A and B'}, '⇄'),
        h('span', {class: 'swatch', style: `background:${COL.runs[1]}`}), 'B', sel(b, 'B'))),
    h('div', {class: 'ep-title'}, h('h1', {}, task, ' ', h('span', {class: 'seed'}, `seed ${seed}`))));
  const tracks = [];
  const cards = h('div', {class: 'info-row'});
  ds.forEach((d, k) => {
    const tag = k ? 'B: ' : 'A: ';
    if (!d || d.error) {
      cards.append(h('div', {class: 'card'}, h('h3', {}, `${tag}${d ? d.run : 'no run chosen'}`),
        h('p', {class: 'muted', style: 'margin:0'}, d ? d.error : 'Choose a run above.')));
      return;
    }
    const card = episodeCard(tag.slice(0, 1), d.run, d.episode, d.server_cameras);
    card.style.borderLeft = `5px solid ${COL.runs[k]}`;
    card.append(h('div', {style: 'margin-top:6px'}, h('a', {href: epURL(d.run, task, seed, rep)}, 'open the episode page →')));
    cards.append(card);
    tracks.push({run: d.run, ep: d.episode, s: d.series, color: COL.runs[k], tag, cams: d.server_cameras, stages: d.stages});
  });
  app.append(cards);
  if (!tracks.length) return;
  const e0 = tracks[0].ep;
  app.append(h('div', {class: 'card', style: 'margin-bottom:10px'},
    h('b', {}, 'π0.5 on this seed: '), e0.ref ? [badge(e0.ref.success, e0.ref.success ? null : e0.ref.termination),
      ` ${e0.ref.steps} steps (${secs(e0.ref.steps)} s), sub-goals ${Math.round((e0.ref.tp ?? 0) * e0.stage_count)}/${e0.stage_count}, score ${fmt(e0.ref.score, 3)}`]
      : h('span', {class: 'muted'}, 'no episode in the reference file')));
  const stages = tracks[0].stages;
  const stagesEl = h('div');
  app.append(stagesEl);
  const clock = buildPlayer(app, tracks, true);
  stagesEl.append(stageChips(stages, tracks, clock));
  app.append(howTo(e0, true));
  buildCharts(app, tracks, stages, clock, true);
  app.append(h('h2', {style: 'font-size:16px;margin:26px 0 0'}, 'Official metrics'),
    metricsTable([...tracks.map(t => ({label: `${t.tag.slice(0, 1)} · ${t.run}`, color: t.color, ep: t.ep})),
      {label: 'π0.5, same seed', ep: e0.ref}]));
  bindKeys(clock, {});
}

// ── player: one clock drives the videos, the scrubber and every chart's playhead ──
class Clock {
  constructor(n) {
    this.n = Math.max(1, n);
    this.t = 0.5 / FPS;          // seconds; frame i covers [i, i + 1) / FPS, seeks land mid-frame
    this.rate = 1;
    this.playing = false;
    this.videos = [];
    this.subs = [];
    this.last = 0;
    this.shown = -1;
    this.tick = this.tick.bind(this);
  }
  get frame() { return Math.min(this.n - 1, Math.max(0, Math.floor(this.t * FPS))); }
  on(fn) { this.subs.push(fn); fn(this.frame, this); }
  emit(force) {
    const f = this.frame;
    if (force || f !== this.shown) { this.shown = f; for (const fn of this.subs) fn(f, this); }
  }
  addVideo(el, n) {
    const v = {el, n, ok: false};
    this.videos.push(v);
    el.addEventListener('loadedmetadata', () => { v.ok = true; el.playbackRate = this.rate; this.sync(true); });
    el.addEventListener('error', () => { v.ok = false; });
  }
  master() {  // the clock follows a video that covers the whole timeline while it plays
    return this.videos.find(v => v.ok && v.n >= this.n) || null;
  }
  sync(hard) {  // bring the videos to the clock time; a video past its own end holds its last frame
    const m = this.playing ? this.master() : null;
    for (const v of this.videos) {
      if (!v.ok) continue;
      const end = (v.n - 0.5) / FPS, want = Math.min(this.t, end);
      if (this.playing && this.t < end) {
        if (v.el.paused) {  // (also the master, when it finished loading after play was pressed)
          v.el.currentTime = want;
          v.el.playbackRate = this.rate;
          v.el.play().catch(() => {});
        } else if (v !== m && Math.abs(v.el.currentTime - want) > 0.15) v.el.currentTime = want;  // the master is the time source
      } else {
        if (!v.el.paused) v.el.pause();
        if (hard || Math.abs(v.el.currentTime - want) > 0.02) v.el.currentTime = want;
      }
    }
  }
  play() {
    if (this.playing) return;
    if (this.frame >= this.n - 1) this.t = 0.5 / FPS;
    this.playing = true;
    const m = this.master();
    if (m) { m.el.currentTime = this.t; m.el.playbackRate = this.rate; m.el.play().catch(() => {}); }
    this.last = performance.now();
    requestAnimationFrame(this.tick);
    this.emit(true);
  }
  pause() {
    if (!this.playing) return;
    this.playing = false;
    for (const v of this.videos) if (v.ok) v.el.pause();
    this.t = (this.frame + 0.5) / FPS;
    this.sync(true);
    this.emit(true);
  }
  toggle() { if (this.playing) this.pause(); else this.play(); }
  seek(frame) {
    this.t = (Math.min(this.n - 1, Math.max(0, Math.round(frame))) + 0.5) / FPS;
    const m = this.playing ? this.master() : null;
    if (m) m.el.currentTime = this.t;
    this.sync(true);
    this.emit(true);
  }
  step(d) { this.pause(); this.seek(this.frame + d); }
  setRate(r) { this.rate = r; for (const v of this.videos) v.el.playbackRate = r; }
  tick(now) {
    if (!this.playing) return;
    const m = this.master();
    if (m && !m.el.paused && m.el.readyState >= 2) this.t = m.el.currentTime;
    else this.t += ((now - this.last) / 1000) * this.rate;  // no playable video: a plain timer
    this.last = now;
    if (this.t >= this.n / FPS) {  // stop on the last recorded frame (before the 1 s hold)
      this.t = (this.n - 0.5) / FPS;
      this.playing = false;
      for (const v of this.videos) if (v.ok) v.el.pause();
      this.sync(true);
      this.emit(true);
      return;
    }
    this.sync(false);
    this.emit(false);
    requestAnimationFrame(this.tick);
  }
}

function buildPlayer(root, tracks, compare) {
  const n = Math.max(1, ...tracks.map(t => t.s.frames || 0));
  const clock = new Clock(n);
  const vids = h('div', {class: `videos${compare ? ' side' : ''}`});
  for (const t of tracks) {
    const msg = h('div', {class: 'vmsg'});
    const box = h('div', {class: 'vbox', style: t.color ? `border-top-color:${t.color}` : ''});
    if (t.ep.video && t.s.frames) {
      const v = h('video', {src: fileURL(t.run, t.ep.video), muted: true, playsinline: true, preload: 'auto'});
      v.muted = true;
      v.addEventListener('click', () => clock.toggle());
      v.addEventListener('error', () => {
        box.classList.add('err');
        msg.textContent = 'This browser could not play the video (H.264 MP4). The charts and controls still work.';
      });
      clock.addVideo(v, t.s.frames);
      box.append(v);
    } else {
      box.classList.add('err');
      msg.textContent = t.s.frames ? 'No video for this episode.' : 'This episode was not recorded (no per-frame data).';
      box.append(h('div', {style: 'aspect-ratio:1024/312'}));
    }
    box.append(msg);
    if (compare) {
      box.append(h('span', {class: 'vlabel'}, h('span', {class: 'swatch', style: `background:${t.color}`}),
        `${t.tag}${t.run} · `, t.ep.success ? '✓ success' : `✗ ${t.ep.termination}`, ` · ${t.s.frames || 0} steps`));
    }
    const cams = t.s.video_cameras || [];
    const camRow = h('div', {class: 'camnames', style: `grid-template-columns:repeat(${Math.max(1, cams.length)},1fr)`},
      cams.map(c => h('span', {}, c.replace('_', ' '), t.cams && !t.cams.includes(c) ? ' (not a policy input)' : '')));
    vids.append(h('div', {}, box, camRow));
  }
  const playBtn = h('button', {class: 'play', onclick: () => clock.toggle()}, '▶ Play');
  const scrub = h('input', {type: 'range', min: 0, max: n - 1, step: 1, value: 0, 'aria-label': 'frame'});
  scrub.addEventListener('input', () => clock.seek(+scrub.value));
  const label = h('span', {class: 'clock'});
  const speed = h('select', {'aria-label': 'playback speed', title: 'playback speed'},
    [0.25, 0.5, 1, 1.5, 2].map(r => h('option', {value: r, selected: r === 1}, `${r}×`)));
  speed.addEventListener('change', () => clock.setRate(+speed.value));
  const layout = compare && h('button', {
    title: 'videos side by side or stacked',
    onclick: () => { vids.classList.toggle('side'); layout.textContent = vids.classList.contains('side') ? 'stack videos' : 'side by side'; },
  }, 'stack videos');
  clock.on(f => {
    scrub.value = f;
    label.textContent = `step ${f + 1} / ${n}  ·  t = ${(f / FPS).toFixed(2)} s`;
    playBtn.textContent = clock.playing ? '❚❚ Pause' : '▶ Play';
  });
  root.append(h('section', {class: 'player'}, vids,
    h('div', {class: 'controls'}, playBtn,
      h('button', {onclick: () => clock.step(-1), title: 'previous frame (←)'}, '◀ frame'),
      h('button', {onclick: () => clock.step(1), title: 'next frame (→)'}, 'frame ▶'),
      scrub, label, h('span', {}, 'speed ', speed), layout),
    h('div', {class: 'keys'}, h('kbd', {}, 'space'), ' play/pause · ', h('kbd', {}, '←'), ' ', h('kbd', {}, '→'),
      ' one frame (with ', h('kbd', {}, 'shift'), ': 10) · ', h('kbd', {}, 'Home'), ' ', h('kbd', {}, 'End'),
      compare ? '' : [' · ', h('kbd', {}, 'p'), ' ', h('kbd', {}, 'n'), ' previous / next episode'],
      ' · click the video to play/pause')));
  return clock;
}

function bindKeys(clock, nav) {
  document.addEventListener('keydown', ev => {
    const tgt = ev.target;
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (tgt.closest('select, textarea, input:not([type=range])')) return;
    if (tgt.closest('button, a') && (ev.key === ' ' || ev.key === 'Enter')) return;  // native activation
    const isRange = tgt.matches('input[type=range]');
    const k = ev.key;
    if (k === ' ') { ev.preventDefault(); clock.toggle(); }
    else if (isRange) return;  // the scrubber's own arrow / Home / End keys seek through its input event
    else if (k === 'ArrowLeft' || k === 'ArrowRight') {
      ev.preventDefault();
      clock.step((k === 'ArrowLeft' ? -1 : 1) * (ev.shiftKey ? 10 : 1));
    } else if (k === 'Home') { ev.preventDefault(); clock.pause(); clock.seek(0); }
    else if (k === 'End') { ev.preventDefault(); clock.pause(); clock.seek(clock.n - 1); }
    else if (k === 'n' && nav.next) location.href = nav.next;
    else if (k === 'p' && nav.prev) location.href = nav.prev;
  });
}

// ── charts ───────────────────────────────────────────────────────────────────
const STEPPED = window.uPlot ? uPlot.paths.stepped({align: 1}) : null;  // uPlot comes from the CDN
const AXIS = {stroke: COL.ink2, font: `12px ${FONT}`, grid: {stroke: COL.grid, width: 1}, ticks: {stroke: COL.tick, width: 1, size: 4}};
const Y_SIZE = 60;  // every chart's y-axis gutter, so plot areas line up down the page

const padTo = (arr, n) => {
  const out = new Array(n).fill(null);
  if (arr) for (let i = 0; i < Math.min(n, arr.length); i++) out[i] = arr[i];
  return out;
};
const mapv = (arr, fn) => (arr ? arr.map(v => (v == null ? null : fn(v))) : null);
const rgba = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};
const minSpan = (span, floorAt0) => (u, lo, hi) => {
  if (lo == null || hi == null) return floorAt0 ? [0, span] : [-span / 2, span / 2];
  if (floorAt0) return [0, Math.max(span, hi * 1.1)];
  const c = (lo + hi) / 2, half = Math.max(span / 2, ((hi - lo) / 2) * 1.12);
  return [c - half, c + half];
};
const flips = cmd => {
  let k = 0;
  if (cmd) for (let i = 1; i < cmd.length; i++) if (cmd[i] != null && cmd[i - 1] != null && (cmd[i] > 0.5) !== (cmd[i - 1] > 0.5)) k++;
  return k;
};

class ChartGroup {
  constructor(clock, n, tickEvery) {
    this.clock = clock;
    this.xs = Array.from({length: n}, (_, i) => i / FPS);
    this.tickEvery = tickEvery;
    this.charts = [];
    this.hover = false;  // while the mouse is over a chart, legends follow it; otherwise they show the current frame
    clock.on(f => { for (const c of this.charts) c.place(f / FPS); });
    let timer = null;
    window.addEventListener('resize', () => {
      clearTimeout(timer);
      timer = setTimeout(() => { for (const c of this.charts) c.u.setSize({width: c.plot.clientWidth, height: c.height}); }, 120);
    });
  }
  zoom(min, max) { for (const c of this.charts) c.u.setScale('x', {min, max}); }
  legends() { if (!this.hover) for (const c of this.charts) c.u.setLegend({idx: this.clock.frame}); }
  reset() { this.zoom(this.xs[0], this.xs[this.xs.length - 1]); }
  drawTicks(u) {  // policy calls: a faint full-height line (when not too dense) and a short dark tick at the top
    const every = this.tickEvery;
    const {min, max} = u.scales.x;
    if (!every || min == null) return;
    const step = every / FPS, pr = uPlot.pxRatio, {top, height} = u.bbox, ctx = u.ctx;
    const k0 = Math.ceil(min / step - 1e-9), k1 = Math.floor(max / step + 1e-9);
    const full = k1 - k0 < 140;
    ctx.save();
    ctx.lineWidth = pr;
    for (let k = k0; k <= k1; k++) {
      const x = Math.round(u.valToPos(k * step, 'x', true)) + 0.5;
      ctx.beginPath();
      if (full) { ctx.strokeStyle = 'rgba(25,25,25,0.07)'; ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); ctx.beginPath(); }
      ctx.strokeStyle = 'rgba(25,25,25,0.45)';
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + 6 * pr);
      ctx.stroke();
    }
    ctx.restore();
  }
  add(parent, spec) {
    const plot = h('div', {class: 'plot'});
    parent.append(h('div', {class: 'chart'},
      h('div', {class: 'ttl'}, spec.arm ? h('span', {class: 'arm', style: `background:${spec.arm}`}) : '', spec.title),
      spec.sub && h('div', {class: 'sub'}, spec.sub), plot));
    const group = this;
    const ph = h('div', {class: 'playhead'});
    const series = [{label: 'time', value: (u, v) => (v == null ? '–' : `${v.toFixed(2)} s (step ${Math.round(v * FPS) + 1})`)}];
    for (const s of spec.series) {
      series.push(clean({
        label: s.label, stroke: s.color, width: s.width ?? 2, dash: s.dash, fill: s.fill, fillTo: s.fillTo,
        paths: s.stepped ? STEPPED : undefined, points: {show: false}, spanGaps: false,
        value: s.value || ((u, v) => (v == null ? '–' : `${fmt(v, s.digits ?? 2)}${s.unit || ''}`)),
      }));
    }
    const chart = {plot, height: spec.height, u: null, place: null};
    const opts = {
      width: Math.max(200, plot.clientWidth || parent.clientWidth || 600),
      height: spec.height,
      padding: [8, 10, 0, 0],
      cursor: {sync: {key: 'rbe', setSeries: false}, drag: {x: true, y: false, setScale: false}, points: {show: false}, y: false},
      legend: {show: spec.legend !== false, live: true},
      scales: {x: {time: false}, y: clean({range: spec.range})},
      axes: [
        {...AXIS, size: 30, values: (u, sp) => sp.map(v => `${+v.toFixed(2)} s`)},
        clean({...AXIS, size: Y_SIZE, splits: spec.splits, values: spec.values}),
      ],
      series,
      hooks: {
        drawAxes: [u => group.drawTicks(u)],
        draw: spec.draw ? [u => spec.draw(u)] : [],
        setSelect: [u => {
          if (u.select.width < 4) return;
          const a = u.posToVal(u.select.left, 'x'), b = u.posToVal(u.select.left + u.select.width, 'x');
          u.setSelect({left: 0, top: 0, width: 0, height: 0}, false);
          group.zoom(a, b);
        }],
        setScale: [(u, key) => { if (key === 'x' && chart.place) chart.place(group.clock.frame / FPS); }],
      },
    };
    const u = new uPlot(opts, [this.xs, ...spec.series.map(s => s.values)], plot);
    chart.u = u;
    u.over.append(ph);
    chart.place = t => {
      if (!group.hover) u.setLegend({idx: Math.round(t * FPS)});
      const {min, max} = u.scales.x;
      if (min == null || t < min || t > max) { ph.style.display = 'none'; return; }
      ph.style.display = '';
      ph.style.left = `${u.valToPos(t, 'x')}px`;
    };
    let downX = null;
    u.over.addEventListener('mousedown', ev => { downX = ev.clientX; });
    u.over.addEventListener('mouseup', ev => {
      if (downX != null && Math.abs(ev.clientX - downX) < 4) {
        const x = ev.clientX - u.over.getBoundingClientRect().left;
        group.clock.seek(Math.round(u.posToVal(x, 'x') * FPS));
      }
      downX = null;
    });
    u.over.addEventListener('dblclick', () => group.reset());
    u.over.addEventListener('mouseenter', () => { group.hover = true; });
    u.over.addEventListener('mouseleave', () => { group.hover = false; setTimeout(() => group.legends(), 0); });
    this.charts.push(chart);
    chart.place(this.clock.frame / FPS);
    return chart;
  }
}

function buildCharts(root, tracks, stages, clock, compare) {
  const n = Math.max(1, ...tracks.map(t => t.s.frames || 0));
  if (!window.uPlot) {
    root.append(errBox('The charts need uPlot from cdn.jsdelivr.net, which did not load (offline?).'));
    return;
  }
  if (!tracks.some(t => t.s.frames)) {
    root.append(h('p', {class: 'muted'}, 'No per-frame data for this episode (not recorded).'));
    return;
  }
  const every = tracks[0].ep.n_exec;
  const group = new ChartGroup(clock, n, every);
  root.append(h('div', {class: 'charts-head'}, h('h2', {}, 'What happened, step by step'),
    h('span', {class: 'muted'}, `Shared time axis (s). Black line = current frame (legends show its values; hover a chart to read others). Click to seek, drag to zoom, double-click to reset. ` +
      `Grey ticks at the top = policy calls (every ${every ?? '?'} steps).`)));
  const P = arr => padTo(arr, n);
  const colorOf = (t, arm) => (compare ? t.color : arm.color);
  const lbl = (t, text) => (compare ? `${t.tag}${text}` : text);
  const full = spec => { const row = h('div', {class: 'chart-row'}); root.append(row); group.add(row, spec); };
  const pair = make => {
    const row = h('div', {class: 'chart-row two'});
    root.append(row);
    for (const arm of ARMS) group.add(row, make(arm));
  };

  // 1. sub-goal lanes
  const J = Math.max(stages.length, ...tracks.map(t => (t.s.stage_flags || []).length));
  if (J) {
    const K = tracks.length;
    const series = [];
    const bandOf = (j, k) => {  // lane j (sub-goal j + 1, top to bottom) spans y in [J-1-j, J-j]; bands in its lower part
      const base = J - 1 - j, bh = 0.52 / K;
      const lo = base + 0.08 + (K - 1 - k) * bh;
      return [lo, lo + bh * 0.84];
    };
    tracks.forEach((t, k) => {
      const color = compare ? t.color : COL.lane;
      for (let j = 0; j < J; j++) {
        const [lo, hi] = bandOf(j, k);
        series.push({
          label: lbl(t, `${j + 1}`), color, width: 1, fill: rgba(color, 0.55), fillTo: lo, stepped: true,
          values: P(mapv((t.s.stage_flags || [])[j], v => (v > 0.5 ? hi : lo))),
          value: (u, v) => (v == null ? '–' : v > lo + 1e-6 ? 'reached' : 'not yet'),
        });
      }
      if (!compare && t.s.pred_stage) {
        for (let j = 0; j < Math.min(J, t.s.pred_stage.length); j++) {
          const [lo, hi] = bandOf(j, k);
          series.push({label: `model P(${j + 1})`, color: COL.ink, width: 1, dash: [3, 3],
            values: P(mapv(t.s.pred_stage[j], p => lo + (hi - lo) * Math.min(1, Math.max(0, p))))});
        }
      }
    });
    full({
      title: 'Sub-goals reached over time (stage flags)',
      sub: compare ? 'In each lane: upper band = A, lower band = B. A band fills when that run reaches the sub-goal.'
        : `A lane fills from the moment the evaluator sees the sub-goal reached.${tracks[0].s.pred_stage ? ' Dashed: the model\'s own predicted probability.' : ''}`,
      height: J * 40 + 38, legend: false, series, range: [0, J],
      splits: () => Array.from({length: J + 1}, (_, i) => i), values: (u, sp) => sp.map(() => ''),
      draw: u => {
        const ctx = u.ctx, pr = uPlot.pxRatio;
        ctx.save();
        ctx.font = `${12 * pr}px ${FONT}`;
        ctx.textAlign = 'left';  // uPlot leaves the y-axis labels' right alignment on the context
        ctx.textBaseline = 'middle';
        ctx.fillStyle = COL.ink;
        for (let j = 0; j < J; j++) {
          const y = u.valToPos(J - 1 - j + 0.8, 'y', true);
          const first = tracks.map(t => (t.s.stage_first || [])[j]);
          const when = compare
            ? tracks.map((t, k) => `${t.tag}${first[k] == null ? 'not reached' : `${(first[k] / FPS).toFixed(2)} s`}`).join('   ')
            : (first[0] == null ? 'not reached' : `reached at ${(first[0] / FPS).toFixed(2)} s`);
          ctx.fillText(`${j + 1}. ${stages[j] || `stage ${j + 1}`}  —  ${when}`, u.bbox.left + 6 * pr, y);
        }
        ctx.restore();
      },
    });
  }

  // 2. grippers
  pair(arm => {
    const series = [];
    const fl = [];
    for (const t of tracks) {
      const cmd = (t.s.grip_cmd || [])[arm.i], st = (t.s.grip_state || [])[arm.i];
      fl.push(`${compare ? t.tag : ''}${flips(cmd)} command flip${flips(cmd) === 1 ? '' : 's'}`);
      series.push({label: lbl(t, 'command'), color: colorOf(t, arm), width: 1.5, dash: [5, 4], stepped: true,
        values: P(cmd), value: (u, v) => (v == null ? '–' : v > 0.5 ? 'close' : 'open')});
      series.push({label: lbl(t, 'measured closure'), color: colorOf(t, arm), width: 2.25, values: P(mapv(st, v => 1 - v))});
    }
    return {
      arm: arm.color, title: `${arm.name} gripper: command vs actual  (${fl.join(', ')})`,
      sub: 'dashed = commanded open/closed · solid = how far the fingers closed (1 − opening)',
      height: 130, series, range: [-0.1, 1.1], splits: () => [0, 1], values: (u, sp) => sp.map(v => (v === 0 ? 'open' : 'closed')),
    };
  });

  // 3. hand positions
  const AX3 = [['x', 'forward (+) / back'], ['y', 'toward its left (+) / right'], ['z', 'up (+) / down']];
  AX3.forEach(([c, what], ci) => pair(arm => ({
    arm: arm.color, title: `${arm.name} hand ${c}: ${what}`, sub: ci === 0 ? 'change since the first frame, cm' : null,
    height: 120, range: minSpan(2, false),
    series: tracks.map(t => {
      const v = ((t.s.ee_pos || [])[arm.i] || [])[ci];
      const v0 = v && v.find(x => x != null);
      return {label: lbl(t, `${c} (cm)`), color: colorOf(t, arm), values: P(mapv(v, x => (x - v0) * 100)), digits: 1, unit: ' cm'};
    }),
  })));

  // 4. action size
  pair(arm => ({
    arm: arm.color, title: `${arm.name} hand: commanded move per step`, sub: 'length of the translation the policy asked for, mm per 50 ms step',
    height: 120, range: minSpan(1, true),
    series: tracks.map(t => ({label: lbl(t, 'move'), color: colorOf(t, arm), values: P(mapv((t.s.act_trans || [])[arm.i], v => v * 1000)), digits: 2, unit: ' mm'})),
  }));
  pair(arm => ({
    arm: arm.color, title: `${arm.name} hand: commanded turn per step`, sub: 'angle of the rotation the policy asked for, degrees per step',
    height: 120, range: minSpan(0.5, true),
    series: tracks.map(t => ({label: lbl(t, 'turn'), color: colorOf(t, arm), values: P(mapv((t.s.act_rot || [])[arm.i], v => (v * 180) / Math.PI)), digits: 2, unit: '°'})),
  }));

  // 5. collisions and slips
  if (tracks.some(t => t.s.events)) {
    const names = [['scc', 'self-collisions'], ['ecc', 'scene collisions'], ['sc', 'slips']];
    const series = compare
      ? tracks.map(t => {
        const ev = t.s.events || {};
        const tot = ev.scc && ev.scc.map((_, i) => (ev.scc[i] ?? 0) + (ev.ecc?.[i] ?? 0) + (ev.sc?.[i] ?? 0));
        return {label: lbl(t, 'collisions + slips'), color: t.color, stepped: true, values: P(tot), digits: 0};
      })
      : names.map(([k, name], i) => ({label: name, color: COL.events[i], stepped: true, values: P((tracks[0].s.events || {})[k]), digits: 0}));
    full({title: 'Collisions and slips so far', sub: 'running counts from the official metrics (both arms)', height: 120,
      range: minSpan(1, true), series});
  }

  // 6. the model's own value predictions, when the policy has such heads
  const hasPred = tracks.some(t => t.s.pred_success || t.s.pred_completion);
  if (hasPred) {
    const series = [];
    for (const t of tracks) {
      if (t.s.pred_success) series.push({label: lbl(t, 'P(success)'), color: compare ? t.color : COL.events[0], stepped: true, values: P(t.s.pred_success)});
      if (t.s.pred_completion) series.push({label: lbl(t, 'completion'), color: compare ? t.color : COL.events[1], dash: compare ? [6, 3] : undefined, stepped: true, values: P(t.s.pred_completion)});
    }
    full({title: 'The model\'s own predictions (value heads)', sub: 'held constant over the steps each policy call covers', height: 120, range: [0, 1], series});
  }
}

// ── routing (last, so every class above is defined) ──────────────────────────
const ROUTES = {'/': overviewPage, '/index.html': overviewPage, '/episode': episodePage, '/compare': comparePage};
(ROUTES[location.pathname] || overviewPage)(new URLSearchParams(location.search)).catch(err => {
  console.error(err);
  $('#app').replaceChildren(h('header', {class: 'top'}, h('a', {href: '/'}, 'Overview')), errBox(err));
});
