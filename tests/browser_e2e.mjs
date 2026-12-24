// Real headless Chrome walk-through using the Chrome DevTools Protocol.
// No Playwright dependency; this exercises the actual loopback server, DOM,
// SVG layout, dialogs, polling jobs, download restrictions and report page.
import { spawn } from "node:child_process";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "..");
const SHOTS = process.env.E2E_SHOTS || path.resolve(ROOT, "../agent/evidence/dsh-v1");
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const sleep = ms => new Promise(r => setTimeout(r, ms));

function child(command, args, options = {}) {
  return spawn(command, args, { stdio: ["ignore", "pipe", "pipe"], ...options });
}
async function waitFile(file, timeout = 20000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    try { return await fs.readFile(file, "utf8"); } catch {}
    await sleep(100);
  }
  throw new Error("timeout waiting for " + file);
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    this.errors = [];
    ws.addEventListener("message", e => {
      const m = JSON.parse(e.data);
      if (m.id) {
        const p = this.pending.get(m.id);
        if (p) { this.pending.delete(m.id); m.error ? p.reject(new Error(m.error.message)) : p.resolve(m.result); }
      } else {
        this.events.push(m);
        if (m.method === "Runtime.exceptionThrown") this.errors.push(m.params.exceptionDetails.text || "runtime exception");
        if (m.method === "Log.entryAdded" && m.params.entry.level === "error") this.errors.push(m.params.entry.text);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  }
  async wait(expression, label, timeout = 60000) {
    const end = Date.now() + timeout;
    let last;
    while (Date.now() < end) {
      try { last = await this.eval(expression); if (last) return last; } catch (e) { last = e.message; }
      await sleep(180);
    }
    throw new Error(`timeout waiting for ${label}; last=${JSON.stringify(last)}; text=${(await this.eval("document.body.innerText")).slice(0, 1200)}`);
  }
  click(selector) {
    return this.eval(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw Error('missing ${selector}');e.click();return true})()`);
  }
  clickText(text, scope = "document") {
    return this.eval(`(()=>{const e=[...${scope}.querySelectorAll('button')].find(x=>x.textContent.trim()===${JSON.stringify(text)});if(!e)throw Error('missing button ${text}');e.click();return true})()`);
  }
  set(selector, value) {
    return this.eval(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw Error('missing ${selector}');e.value=${JSON.stringify(String(value))};e.dispatchEvent(new Event('change',{bubbles:true}));e.dispatchEvent(new Event('input',{bubbles:true}));return true})()`);
  }
  async accept() {
    await this.wait("document.querySelector('#accept') && !document.querySelector('#accept').disabled && document.querySelector('#modal').open", "confirmation modal");
    await this.click("#accept");
  }
  async shot(name) {
    await fs.mkdir(SHOTS, { recursive: true });
    const r = await this.send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    await fs.writeFile(path.join(SHOTS, name), Buffer.from(r.data, "base64"));
  }
}

let server, chrome, cdp, tmp;
try {
  tmp = await fs.mkdtemp(path.join(os.tmpdir(), "risk-os-browser-"));
  server = child("python3", ["-B", "launch.py", "--home", path.join(tmp, "home"), "--port", "0", "--no-browser"], { cwd: ROOT, env: { ...process.env, PYTHONUNBUFFERED: "1" } });
  let serverOut = "", serverErr = "";
  server.stdout.on("data", b => serverOut += b);
  server.stderr.on("data", b => serverErr += b);
  let url;
  for (let i = 0; i < 100 && !url; i++) {
    url = serverOut.match(/http:\/\/127\.0\.0\.1:\d+\/#auth=\S+/)?.[0];
    if (!url) await sleep(100);
  }
  if (!url) throw new Error("server did not print a URL: " + serverOut + serverErr);

  const profile = path.join(tmp, "chrome");
  chrome = child(CHROME, ["--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
    "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"]);
  const port = (await waitFile(path.join(profile, "DevToolsActivePort"))).split("\n")[0].trim();
  let target;
  for (let i = 0; i < 100 && !target; i++) {
    try {
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      target = pages.find(p => p.type === "page");
    } catch {}
    if (!target) await sleep(100);
  }
  if (!target) throw new Error("Chrome page target missing");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.addEventListener("open", resolve); ws.addEventListener("error", reject); });
  cdp = new Cdp(ws);
  await cdp.send("Runtime.enable"); await cdp.send("Page.enable"); await cdp.send("Log.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  await cdp.send("Page.navigate", { url });

  // 1. Real demo upload -> frozen sample.
  await cdp.wait("document.querySelector('#demo')", "upload screen");
  await cdp.click("#demo");
  await cdp.wait("document.querySelector('#freeze')", "role confirmation");
  for (const [id, value] of Object.entries({ purpose: "合成数据功能验收", label: "目标 target=1 为模拟事件", period: "本数据为内置合成演练", limits: "仅验证流程，不用于业务决策" })) await cdp.set("#" + id, value);
  await cdp.click("#freeze"); await cdp.accept();
  await cdp.wait("document.querySelector('#next')", "sample explore after freeze");
  await cdp.click("#next");
  await cdp.wait("document.querySelector('#analyze')", "feature analysis entry");

  // 2. Feature analysis -> combined chart -> isolated adjustment -> version switch.
  await cdp.click("#analyze"); await cdp.accept();
  await cdp.wait("document.querySelectorAll('button.feature-name').length>0", "feature table");
  await cdp.clickText("debt_ratio", "document");
  await cdp.wait("document.querySelector('#modal').open && document.querySelector('#modal .combo-chart svg')", "feature combo chart");
  const chart = await cdp.eval("(()=>{const c=document.querySelector('.combo-chart');return {text:c.innerText,rects:c.querySelectorAll('rect').length,lines:c.querySelectorAll('polyline').length}})()");
  if (!chart.text.includes("记录数（左轴）") || !chart.text.includes("事件率（右轴）") || chart.rects < 2 || chart.lines < 1) throw new Error("combo chart incomplete: " + JSON.stringify(chart));
  await cdp.shot("01-feature-bin-eventrate-chart.png");
  await cdp.set("#method", "manual"); await cdp.set("#cuts", "0.2,0.5,0.8"); await cdp.set("#adjustReason", "浏览器验收：只调整 debt_ratio");
  await cdp.accept();
  await cdp.wait("!document.querySelector('#modal').open && [...document.querySelectorAll('button.feature-name')].some(b=>b.textContent==='debt_ratio' && b.closest('tr').innerText.includes('调整 1 次'))", "one feature adjusted");
  await cdp.clickText("debt_ratio", "document");
  await cdp.wait("document.querySelector('#modal').open && document.querySelector('#modal-body').innerText.includes('当前为规则 v2')", "rule v2 shown");
  const beforeUseV1 = await cdp.eval("document.querySelector('#context').innerText");
  await cdp.eval("(()=>{const r=[...document.querySelectorAll('#modal-body tr')].find(x=>x.cells[0].innerText.trim()==='v1');if(!r)throw Error('v1 missing');r.querySelector('button').click();return true})()");
  await cdp.accept();
  await cdp.wait(`!document.querySelector('#modal').open && document.querySelector('#context').innerText!==${JSON.stringify(beforeUseV1)}`, "historical version applied");
  await cdp.clickText("debt_ratio", "document");
  await cdp.wait("document.querySelector('#modal-body').innerText.includes('当前为规则 v1')", "rule v1 active");
  const beforeUseV2 = await cdp.eval("document.querySelector('#context').innerText");
  await cdp.eval("(()=>{const r=[...document.querySelectorAll('#modal-body tr')].find(x=>x.cells[0].innerText.trim()==='v2');if(!r)throw Error('v2 missing');r.querySelector('button').click();return true})()");
  await cdp.accept();
  await cdp.wait(`!document.querySelector('#modal').open && document.querySelector('#context').innerText!==${JSON.stringify(beforeUseV2)}`, "current v2 restored");
  await cdp.clickText("debt_ratio", "document");
  await cdp.wait("document.querySelector('#modal-body').innerText.includes('当前为规则 v2')", "v2 restored verification");
  await cdp.click("#close");
  await cdp.click("#next");
  await cdp.wait("document.querySelector('#fit')", "training page");

  // 3. Real LR Stepwise path; confirm evidence is visible.
  await cdp.set("#screening", "stepwise"); await cdp.set("#maxFeatures", "3");
  await cdp.click("#fit"); await cdp.accept();
  await cdp.wait("document.querySelector('#curve')", "training completed and validation rendered", 120000);
  await cdp.eval("document.querySelector('#flow [data-step=\"2\"]').click()");
  await cdp.wait("document.querySelector('#content').innerText.includes('当前候选') && document.querySelector('#content').innerText.includes('特征筛选过程')", "screening evidence", 120000);
  const screen = await cdp.eval("document.querySelector('#content').innerText");
  if (!screen.includes("forward_stepwise_bic") || !screen.includes("真实前向 Stepwise")) throw new Error("stepwise evidence label missing");
  await cdp.click("#toVal");
  await cdp.wait("document.querySelector('#curve')", "validation page");
  await cdp.set("#curve", "ks");
  await cdp.wait("document.querySelector('#evidence').innerText.includes('KS 明细') && document.querySelector('#evidence').innerText.includes('纵轴最大值自动取')", "KS evidence and dynamic axis");
  const ks = await cdp.eval(`(()=>{const e=document.querySelector('#evidence');return {text:e.innerText,svg:e.querySelector('svg')?.innerText||'',wide:document.documentElement.scrollWidth>window.innerWidth+1}})()`);
  if (!ks.text.includes("累计坏占比") || !ks.text.includes("分组 KS") || !ks.text.includes("纵轴最大值自动取")) throw new Error("KS table/text missing");
  if (ks.wide) throw new Error("desktop layout has page-level horizontal overflow");
  await cdp.shot("02-validation-ks-evidence.png");
  for (const width of [1024, 390]) {
    await cdp.send("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: false });
    await sleep(250);
    const overflow = await cdp.eval("document.documentElement.scrollWidth>window.innerWidth+1");
    if (overflow) throw new Error(`layout overflow at ${width}px`);
  }
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  await cdp.click("#explain"); await cdp.accept();
  await cdp.wait("document.querySelector('#content').innerText.includes('贡献加和最大误差')", "SHAP explanation", 120000);
  await cdp.click("#lock"); await cdp.accept();
  await cdp.wait("document.querySelector('#evaluate')", "lock then evaluate button");
  await cdp.click("#evaluate"); await cdp.accept();
  await cdp.wait("document.querySelector('#content').innerText.includes('已完成测试评估')", "test evaluation", 120000);
  await cdp.click("#toReport");
  await cdp.wait("document.querySelector('#make')", "report page");
  await cdp.click("#make"); await cdp.accept();
  const review = await cdp.wait("(()=>{const a=document.querySelector('[data-review]');return a?{href:a.getAttribute('href'),ticket:a.dataset.review}:null})()", "review link", 120000);
  await cdp.eval(`location.href=${JSON.stringify(review.href)}+'#auth='+encodeURIComponent(${JSON.stringify(review.ticket)})`);

  // 4. Actual read-only report snapshot, evidence appendix and restrictions.
  await cdp.wait("document.querySelector('#report').innerText.includes('证据附录')", "report evidence appendix", 60000);
  const reportText = await cdp.eval("document.querySelector('#report').innerText");
  for (const needle of ["特征调整过程", "debt_ratio", "模型训练迭代与候选", "KS 明细", "SHAP 解释摘要", "证据附录"]) {
    if (!reportText.includes(needle)) throw new Error("report missing " + needle);
  }
  await cdp.shot("03-report-evidence-appendix.png");
  const copied = await cdp.eval("(()=>{const ev=new ClipboardEvent('copy',{bubbles:true,cancelable:true});return !document.querySelector('#report').dispatchEvent(ev)})()");
  if (!copied) throw new Error("copy event was not prevented on report");
  if (cdp.errors.length) throw new Error("browser console errors: " + JSON.stringify(cdp.errors));
  console.log("BROWSER E2E OK: demo → freeze → analyze → adjust → history → stepwise → KS → SHAP → test → report");
} finally {
  try { cdp?.ws.close(); } catch {}
  try { chrome?.kill("SIGTERM"); } catch {}
  try { server?.kill("SIGTERM"); } catch {}
  if (tmp) { await sleep(200); await fs.rm(tmp, { recursive: true, force: true }).catch(() => {}); }
}
