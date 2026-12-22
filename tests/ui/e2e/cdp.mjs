// Drive one headless browser over the DevTools Protocol. Uses only Node. Never attaches to a browser in use.
import {spawn} from "node:child_process";
import {existsSync, mkdtempSync, readdirSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const NAMES = new Set(["chrome-headless-shell", "chrome-headless-shell.exe", "headless_shell"]);

function search(folder, depth) {
  if (depth < 0 || !existsSync(folder)) return null;
  const entries = readdirSync(folder, {withFileTypes: true});
  const found = entries.find(entry => entry.isFile() && NAMES.has(entry.name));
  if (found) return join(folder, found.name);
  for (const entry of entries) {
    const inner = entry.isDirectory() && search(join(folder, entry.name), depth - 1);
    if (inner) return inner;
  }
  return null;
}

// ORPHEUS_BROWSER wins. Otherwise use the copy that `remotion browser ensure` leaves for rendering.
export function browser() {
  const named = process.env.ORPHEUS_BROWSER;
  if (named) return existsSync(named) ? {path: named} : {reason: "ORPHEUS_BROWSER のファイルがありません: " + named};
  const path = search(join(ROOT, "node_modules/.remotion"), 5);
  return path ? {path} : {reason: "ブラウザがありません。pnpm exec remotion browser ensure を実行するか、ORPHEUS_BROWSER に Chrome 系のブラウザの場所を指定してください"};
}

// For node:test. In CI, ORPHEUS_REQUIRE_BROWSER=1 turns a missing browser into a failure.
export function skipReason() {
  const {path, reason} = browser();
  if (path) return false;
  if (process.env.ORPHEUS_REQUIRE_BROWSER === "1") throw new Error(reason);
  return reason;
}

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

export async function until(check, what, limit = 15000) {
  const stop = Date.now() + limit;
  for (;;) {
    const value = await check();
    if (value) return value;
    if (Date.now() > stop) throw new Error("時間内に終わりません: " + what);
    await wait(40);
  }
}

class Page {
  problems = [];
  dialogs = [];
  accept = true;
  listeners = [];

  constructor(link, session, contexts) {
    this.link = link;
    this.session = session;
    this.contexts = contexts;
  }

  send(method, params = {}) { return this.link(method, params, this.session); }

  // frame: a function that picks an execution context by its page address.
  async run(expression, frame = null) {
    const params = {expression, awaitPromise: true, returnByValue: true, userGesture: true};
    if (frame) {
      const context = [...this.contexts.values()].findLast(item => item.session === this.session && frame(item));
      if (!context) throw new Error("枠がありません");
      params.contextId = context.id;
    }
    const {result, exceptionDetails} = await this.send("Runtime.evaluate", params);
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  }

  async open(url) {
    const loaded = this.once("Page.loadEventFired");
    const {errorText} = await this.send("Page.navigate", {url});
    if (errorText) throw new Error(errorText + ": " + url);
    await loaded;
  }

  once(method) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("時間内に届きません: " + method)), 20000);
      this.listeners.push({method, call: params => { clearTimeout(timer); resolve(params); }});
    });
  }

  heard(method, params) {
    const index = this.listeners.findIndex(item => item.method === method);
    if (index >= 0) this.listeners.splice(index, 1)[0].call(params);
  }

  text(selector) { return this.run(`document.querySelector(${JSON.stringify(selector)}).textContent.trim()`); }

  async box(selector) {
    const box = await this.run(`(() => { const el = document.querySelector(${JSON.stringify(selector)});
      el.scrollIntoView({block: "center"}); const r = el.getBoundingClientRect();
      return {x: r.x, y: r.y, width: r.width, height: r.height}; })()`);
    if (!box.width || !box.height) throw new Error("見えていません: " + selector);
    return box;
  }

  mouse(type, x, y, extra = {}) {
    return this.send("Input.dispatchMouseEvent", {type, x, y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1, ...extra});
  }

  async click(selector) {
    const {x, y, width, height} = await this.box(selector);
    await this.clickAt(x + width / 2, y + height / 2);
  }

  async clickAt(x, y) {
    await this.mouse("mouseMoved", x, y, {button: "none", buttons: 0});
    await this.mouse("mousePressed", x, y);
    await this.mouse("mouseReleased", x, y);
  }

  async dragBy(x, y, dx, halfway = async () => {}) {
    await this.mouse("mouseMoved", x, y, {button: "none", buttons: 0});
    await this.mouse("mousePressed", x, y);
    for (let i = 1; i <= 8; i++) {
      await this.mouse("mouseMoved", x + dx * i / 8, y);
      if (i === 4) await halfway();
    }
    await this.mouse("mouseReleased", x + dx, y);
  }

  async type(selector, text) {
    await this.run(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); el.focus(); el.select?.(); })()`);
    await this.send("Input.insertText", {text});
  }

  async key(key, code = key, modifiers = 0) {
    const windowsVirtualKeyCode = {Enter: 13, Escape: 27, ArrowRight: 39, ArrowLeft: 37}[key] ?? key.toUpperCase().charCodeAt(0);
    for (const type of ["rawKeyDown", "keyUp"]) await this.send("Input.dispatchKeyEvent", {type, key, code, modifiers, windowsVirtualKeyCode});
  }
}

export async function launch({downloads = null} = {}) {
  const {path, reason} = browser();
  if (!path) throw new Error(reason);
  const profile = mkdtempSync(join(tmpdir(), "orpheus-e2e-"));
  const args = ["--headless", "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1", "--user-data-dir=" + profile,
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-component-update", "--disable-gpu",
    "--disable-sync", "--mute-audio", "--autoplay-policy=no-user-gesture-required", "--window-size=1280,900",
    ...(process.env.CI && process.platform === "linux" ? ["--no-sandbox"] : []), "about:blank"];
  const child = spawn(path, args, {stdio: "ignore", windowsHide: true});
  const closed = new Promise(resolve => child.once("exit", resolve));
  let socket;
  try {
    // The browser writes its random port here once it is ready.
    const port = join(profile, "DevToolsActivePort");
    const lines = await until(() => {
      if (child.exitCode !== null) throw new Error("ブラウザを起動できません（終了コード " + child.exitCode + "）");
      let text;
      try { text = readFileSync(port, "utf8").trim().split("\n"); } catch { return null; }   // absent, or still being written
      return text.length === 2 && text;
    }, "ブラウザの起動", 30000);
    socket = new WebSocket("ws://127.0.0.1:" + lines[0].trim() + lines[1].trim());
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = () => reject(new Error("ブラウザへ接続できません")); });
  } catch (error) {
    child.kill();
    await closed;
    rmSync(profile, {recursive: true, force: true, maxRetries: 10, retryDelay: 100});
    throw error;
  }
  let number = 0;
  const pending = new Map(), pages = new Map(), contexts = new Map();
  const send = (method, params = {}, sessionId = undefined) => new Promise((resolve, reject) => {
    pending.set(++number, {resolve, reject, method});
    socket.send(JSON.stringify({id: number, method, params, sessionId}));
  });
  socket.onmessage = ({data}) => {
    const {id, result, error, method, params, sessionId} = JSON.parse(data);
    if (id) {
      const call = pending.get(id);
      pending.delete(id);
      if (error) call.reject(new Error(call.method + ": " + error.message));
      else call.resolve(result);
      return;
    }
    const page = pages.get(sessionId);
    if (method === "Runtime.executionContextCreated") contexts.set(sessionId + ":" + params.context.id, {...params.context, session: sessionId});
    if (method === "Runtime.executionContextDestroyed") contexts.delete(sessionId + ":" + params.executionContextId);
    if (!page) return;
    if (method === "Runtime.exceptionThrown") page.problems.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text);
    if (method === "Runtime.consoleAPICalled" && params.type === "error") page.problems.push(params.args.map(a => a.value ?? a.description).join(" "));
    if (method === "Log.entryAdded" && params.entry.level === "error") page.problems.push(params.entry.text + " " + (params.entry.url ?? ""));
    if (method === "Page.javascriptDialogOpening") {
      page.dialogs.push(params.message);
      page.send("Page.handleJavaScriptDialog", {accept: page.accept}).catch(() => {});
    }
    page.heard(method, params);
  };
  if (downloads) await send("Browser.setDownloadBehavior", {behavior: "allow", downloadPath: downloads});
  return {
    async page() {
      const {targetId} = await send("Target.createTarget", {url: "about:blank"});
      const {sessionId} = await send("Target.attachToTarget", {targetId, flatten: true});
      const page = new Page(send, sessionId, contexts);
      pages.set(sessionId, page);
      for (const domain of ["Page", "Runtime", "Log"]) await page.send(domain + ".enable");
      return page;
    },
    async close() {
      try { await Promise.race([send("Browser.close"), wait(3000)]); } catch { /* already gone */ }
      socket.close();
      if (await Promise.race([closed.then(() => false), wait(3000).then(() => true)])) child.kill();
      await closed;
      rmSync(profile, {recursive: true, force: true, maxRetries: 20, retryDelay: 100});
    },
  };
}
