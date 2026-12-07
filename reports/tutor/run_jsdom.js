// Run a test page in jsdom and print the JSON the driver writes into <pre id="RESULT"> (node run_jsdom.js <html>).
// Needs JSDOM_DIR: a folder where `npm install jsdom` was run.
const { JSDOM } = require(require("path").join(process.env.JSDOM_DIR, "node_modules/jsdom"));
const html = require("fs").readFileSync(process.argv[2], "utf8");
const errors = [];
const vc = new (require(require("path").join(process.env.JSDOM_DIR, "node_modules/jsdom")).VirtualConsole)();
vc.on("jsdomError", (e) => errors.push(String(e.message || e)));
vc.on("error", (e) => errors.push(String(e)));
const dom = new JSDOM(html, { runScripts: "dangerously", url: "https://example.invalid/", pretendToBeVisual: true, virtualConsole: vc,
  beforeParse(w) { w.HTMLElement.prototype.scrollIntoView = function () {}; } });
const t0 = Date.now();
const iv = setInterval(() => {
  const r = dom.window.document.getElementById("RESULT");
  if (r || Date.now() - t0 > 20000) {
    clearInterval(iv);
    const res = r ? JSON.parse(r.textContent) : { error: "timeout" };
    res.consoleErrors = errors;
    console.log(JSON.stringify(res));
    process.exit(0);
  }
}, 50);
