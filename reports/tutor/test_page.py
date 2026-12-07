"""Walk the built tutor page through a session in jsdom (node), with Claude and the store mocked (python3 -I).

    JSDOM_DIR=<folder with npm-installed jsdom> python3 -I test_page.py <out_dir>   # after build.py

Wraps tutor.html with a mock window.claude (sample answers by prompt type, db keeps docs in memory), runs a scripted
session (four placement answers, grading, two correct answers on one skill, "just tell me", "harder", picking a
skill; with --offline, the self-marking path to the end of the bank), then prints what the page did: phase, levels, notes, prompt sizes, what the store holds.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


MOCK = r"""
<script>
window.__prompts = []; window.__store = {};
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
function sampleFn() { throw new Error("only json is used"); }
sampleFn.json = async (prompt, opts) => {
  window.__prompts.push(prompt.length);
  await delay(30);
  if (opts && opts.onText) opts.onText({ text: '{"feedback": "Partial draft', delta: "" });
  if (prompt.includes("DIAGNOSTIC ANSWERS")) return {
    feedback: "You read noise well; selection is weaker.\n\n- start: selection", diag: [
      { id: "D1", verdict: "correct", note: "Named the noise band." }, { id: "D2", verdict: "partial", note: "Missed the cooldown." },
      { id: "D3", verdict: "wrong", note: "Ignored mode averaging." }, { id: "D4", verdict: "partial", note: "Half." }],
    placement: { rl_vs_sl: 1, length: 2, decay: 1, selection: 1, noise: 2, optimiser: 1, runtime: 1, dsrl: 1 },
    misconception: "treats lower loss as better policy", focus: "noise",
    next: { subskill: "noise", question: "MOCK Q1 on noise?", key: "k1", figure: "scoreboard", kind: "apply", difficulty: 2, bank_id: null, retry: false } };
  if (prompt.includes('said \"just tell me\"') || prompt.includes('said "just tell me"')) return {
    feedback: "Take away: ...", verdict: "none", explanation: "The answer is X because 6.6 points.", evidence: [], level_changes: [],
    misconception: "", focus: "noise", next: { subskill: "noise", question: "MOCK retest from another angle?", key: "k3", figure: null, kind: "explain", difficulty: 2, bank_id: null, retry: false }, done: false, summary: "" };
  if (prompt.includes("there is no answer to grade")) return {
    feedback: "", verdict: "none", explanation: "", evidence: [], level_changes: [], misconception: "", focus: "noise",
    next: { subskill: "noise", question: "MOCK new question?", key: "k4", figure: null, kind: "predict", difficulty: 3, bank_id: null, retry: false }, done: false, summary: "" };
  return { feedback: "Holds: the +4.4 is inside the band.", verdict: "correct", explanation: "",
    evidence: [{ subskill: "noise", result: "correct", unprompted: true }],
    level_changes: [{ subskill: "noise", to: 4, why: "two clean checks", edge_case: false }], misconception: "", focus: "noise",
    next: { subskill: "noise", question: "MOCK Q next on noise?", key: "k2", figure: null, kind: "flaw", difficulty: 3, bank_id: null, retry: false }, done: false, summary: "" };
};
const dbMock = { doc: (p) => ({ get: async () => ({ exists: p in window.__store, data: () => window.__store[p] }),
  set: async (d) => { window.__store[p] = JSON.parse(JSON.stringify(d)); } }) };
window.claude = { use: async (name) => { await delay(5); return name === "sample" ? sampleFn : name === "db" ? dbMock : null; } };
</script>
"""

DRIVER = r"""
<script>
(async () => {
  const out = { steps: [] }, wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const snap = (label) => out.steps.push({ label, phase: S.phase, chip: $("phaseChip").textContent, meta: $("qMeta").textContent,
    q: $("qText").textContent.slice(0, 60), levels: { ...S.levels }, since: JSON.parse(JSON.stringify(S.since)), err: $("err").hidden ? "" : $("err").textContent,
    figHidden: $("qFig").hidden, send: $("send").textContent, tell: $("tell").textContent });
  try {
    await wait(100); snap("load");
    for (let i = 0; i < 4; i++) { $("answer").value = "answer " + (i + 1); $("send").click(); await wait(i < 3 ? 20 : 300); }
    snap("after placement");
    $("answer").value = "inside the noise"; $("send").click(); await wait(300); snap("answer 1 (raise blocked: 1 correct)");
    $("answer").value = "still inside"; $("send").click(); await wait(300); snap("answer 2 (raise allowed: one step)");
    $("tell").click(); await wait(300); snap("just tell me");
    $("answer").value = ""; $("send").click(); await wait(50); snap("empty send");
    $("harder").click(); await wait(300); snap("harder");
    document.querySelectorAll("#skills button")[7].click(); await wait(300); snap("pick dsrl");
    out.notes = S.log.flatMap((e) => (e.notes || [])).concat(S.log.filter((e) => e.type !== "qa").map((e) => e.type + ": " + e.text.slice(0, 80)));
    out.thread = $("thread").children.length; out.prompts = window.__prompts; out.asked = S.asked;
    out.storeLevels = window.__store["tutor/state"] && window.__store["tutor/state"].state.levels;
    out.save = $("saveChip").textContent; out.block = stateBlock().split("\n").slice(0, 6);
    out.prompted = S.current.prompted;
  } catch (e) { out.error = String(e && e.stack || e); }
  const pre = document.createElement("pre"); pre.id = "RESULT"; pre.textContent = JSON.stringify(out); document.body.append(pre);
})();
</script>
"""

OFFLINE_DRIVER = r"""
<script>
(async () => {
  const out = { steps: [] }, wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const snap = (label) => out.steps.push({ label, phase: S.phase, meta: $("qMeta").textContent, q: $("qText").textContent.slice(0, 50),
    self: !$("self").hidden, send: $("send").textContent, levels: { ...S.levels }, hint: $("qHint").textContent.slice(0, 80) });
  try {
    await wait(200);
    for (let i = 0; i < 4; i++) { $("answer").value = "a" + i; $("send").click(); await wait(50); }
    snap("after placement (offline)");
    for (let k = 0; k < 40 && S.phase !== "done"; k++) {
      $("answer").value = "x"; $("send").click(); await wait(5);
      if (k === 0) snap("self-mark box open");
      if (k === 1) { $("harder").click(); await wait(5); snap("harder closes the box"); $("send").click(); await wait(5); }
      document.querySelector('[data-mark="correct"]').click(); await wait(5);
    }
    snap("end");
  } catch (e) { out.error = String(e && e.stack || e); }
  const pre = document.createElement("pre"); pre.id = "RESULT"; pre.textContent = JSON.stringify(out); document.body.append(pre);
})();
</script>
"""


def main(out_dir, offline=False):
    out = Path(out_dir)
    page = (out / "tutor.html").read_text()
    test = out / "_test.html"
    test.write_text("<!doctype html><html><head><meta charset=utf-8></head><body>" + (MOCK.replace('name === "sample" ? sampleFn', 'name === "sample" ? null') if offline else MOCK) + page + (OFFLINE_DRIVER if offline else DRIVER) + "</body></html>")
    r = subprocess.run(["node", str(Path(__file__).with_name("run_jsdom.js")), str(test)], capture_output=True, text=True,
                       timeout=120, env={"JSDOM_DIR": os.environ["JSDOM_DIR"], "PATH": os.environ["PATH"]})
    if r.returncode or not r.stdout.strip():
        print("no result:\n", r.stdout[-2000:], r.stderr[-3000:])
        sys.exit(1)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    print(json.dumps(res, indent=1))
    test.unlink()


if __name__ == "__main__":
    main(sys.argv[1], offline="--offline" in sys.argv)
