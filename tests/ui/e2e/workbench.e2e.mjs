// The workbench in a real browser: edit, keep versions, preview, run a command, stop it, and quit.
import {after, before, test} from "node:test";
import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {createServer} from "node:http";
import {existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {launch, skipReason, until} from "./cdp.mjs";

const skip = skipReason();
const python = process.env.ORPHEUS_PYTHON ?? "python";
let work, app, bench, url, errors = "";

before(async () => {
  if (skip) return;
  work = mkdtempSync(join(tmpdir(), "orpheus-bench-"));
  const run = spawnSync(python, [fileURLToPath(new URL("fixture.py", import.meta.url)), work, "--song", "--face"], {encoding: "utf8", timeout: 240000});
  assert.equal(run.status, 0, run.stderr || String(run.error));
  writeFileSync(join(work, "board.html"), `<!doctype html><title>板</title><button>保存</button><script>
    document.querySelector("button").onclick=()=>{const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob(['{"ok":1}'],{type:"application/json"}));a.download="edits.json";a.click()}</script>`);
  bench = spawn(python, ["-m", "mv_pipeline.cli", "workbench", work, "--no-open"], {stdio: ["ignore", "pipe", "pipe"]});
  bench.stderr.on("data", data => { errors += data; });
  url = await until(() => /http:\/\/127\.0\.0\.1:\d+\/#key=[\w-]+/.exec(errors)?.[0], "ワークベンチの起動", 30000);
  app = await launch();
});

after(async () => {
  await app?.close();
  if (bench && bench.exitCode === null) bench.kill();
  if (work) rmSync(work, {recursive: true, force: true, maxRetries: 20, retryDelay: 100});
});

let top;
const frame = item => item.auxData?.isDefault && item.auxData.frameId !== top;

async function shell(page) {
  await page.open(url);
  const {frameTree} = await page.send("Page.getFrameTree");
  top = frameTree.frame.id;
  await until(() => page.run(`document.querySelectorAll(".card").length >= 2`), "画面の一覧");
}

async function openCard(page, text) {
  const old = await page.run(`document.querySelector("#frame").src`);
  await page.run(`[...document.querySelectorAll(".card")].find(x => x.textContent.includes(${JSON.stringify(text)})).click()`);
  await until(async () => {
    // Every open gets a new address, so the previous page cannot pass for this one.
    const now = await page.run(`document.querySelector("#frame").src`);
    if (now === old) return false;
    try { return await page.run(`document.readyState === "complete" && location.href === ${JSON.stringify(now)}`, frame); } catch { return false; }
  }, text);
}

const edits = () => {
  const root = join(work, "orpheus-edits");
  return existsSync(root) ? readdirSync(root, {recursive: true}).map(String).filter(name => /\.\d{4}\./.test(name)) : [];
};

test("edit, autosave, preview the newest version, and continue after reopening", {skip, timeout: 120000}, async () => {
  const page = await app.page();
  await shell(page);
  assert.equal(await page.run("location.hash"), "");
  await openCard(page, "editor/edit.html");
  const source = readFileSync(join(work, "editor/edit.html"), "utf8");
  await until(() => page.run(`document.documentElement.dataset.workbench === "true"`, frame), "枠との接続");
  // The frame can reach neither the key nor the operations.
  assert.equal(await page.run(`(() => { try { return String(localStorage.length); } catch (e) { return e.name; } })()`, frame), "SecurityError");
  assert.equal(await page.run(`(() => { try { return parent.sessionStorage.length; } catch (e) { return e.name; } })()`, frame), "SecurityError");
  assert.equal(await page.run(`fetch("/api/state", {method: "POST", body: "{}"}).then(() => "reached", () => "blocked")`, frame), "blocked");
  assert.equal(await page.run(`document.querySelector("audio").readyState >= 1 || new Promise(r => { document.querySelector("audio").onloadedmetadata = () => r(true); setTimeout(() => r(false), 8000); })`, frame), true);

  await page.run(`document.querySelector("#later").click()`, frame);
  await until(() => page.run(`document.querySelector("#saved").textContent === "自動で保存しました"`), "自動保存");
  assert.deepEqual(edits().map(name => name.slice(-21)), ["cues.edited.0001.json"]);
  await page.run(`document.querySelector("#save").click()`, frame);
  await until(() => page.run(`document.querySelector("#status").textContent.includes("cues.edited.0001.json")`, frame), "保存の返事");

  assert.notEqual(await page.run(`document.querySelector("#pEnd").value`), "");
  await page.type("#pBase", "0/face.png");
  await page.type("#pMouth", "96 70 24");
  await page.type("#pStart", "0.2");
  await page.type("#pEnd", "1");
  await page.click("#pRun");
  await until(() => page.run(`document.querySelector("#pShown video")?.readyState >= 1`), "短い試写", 60000);
  assert.match(await page.text("#pState"), /^版 1 の試写/);
  assert.ok(Math.abs(await page.run(`document.querySelector("#pShown video").duration`) - 0.834) < 0.05);

  const moved = await page.run(`document.querySelector("#seconds").value`, frame);
  await page.click('nav [data-tab="home"]');
  await openCard(page, "editor/edit.html");
  await until(() => page.run(`document.querySelector("#seconds").value === ${JSON.stringify(moved)} || document.querySelector("#notes .chip")?.textContent.includes(Number(${JSON.stringify(moved)}).toFixed(3))`, frame), "続きから");
  assert.equal(readFileSync(join(work, "editor/edit.html"), "utf8"), source);
  assert.deepEqual(page.problems.filter(text => !/api\/state|SecurityError|CORS|ERR_FAILED/.test(text)), []);
});

test("preview edited lyric times, and take a save from another page", {skip, timeout: 90000}, async () => {
  const page = await app.page();
  await shell(page);
  await openCard(page, "song/review.html");
  await until(() => page.run(`document.querySelector("video").readyState >= 1`, frame), "動画の読み込み");
  await page.run(`document.querySelector('[data-stamp="start_s"][data-step="1"]').click()`, frame);
  await until(() => page.run(`document.querySelector("#saved").textContent === "自動で保存しました"`), "自動保存");
  await page.type("#pStart", "0");
  await page.type("#pEnd", "1");
  await page.click("#pRun");
  await until(() => page.run(`document.querySelector("#pShown video")?.readyState >= 1`), "短い試写", 60000);

  await page.click('nav [data-tab="home"]');
  await openCard(page, "board.html");
  await page.run(`document.querySelector("button").click()`, frame);
  await until(() => page.run(`document.querySelector("#notice").textContent.includes("edits.0001.json")`), "別の画面の保存");
  assert.deepEqual(page.problems, []);
});

test("run a command from its form, read a failure, and stop a long one", {skip, timeout: 90000}, async () => {
  const page = await app.page();
  await shell(page);
  const form = async (command, values) => {
    await page.click('nav [data-tab="tools"]');
    await until(() => page.run(`document.querySelectorAll("#commandList button").length > 20`), "命令の一覧");
    await page.run(`[...document.querySelectorAll("#commandList button")].find(x => x.firstChild.data === ${JSON.stringify(command)}).click()`);
    for (const [name, value] of Object.entries(values)) {
      await page.run(`(() => { const el = document.querySelector("#field-${name}"); if (el.type === "checkbox") el.checked = true; else el.value = ${JSON.stringify(value)}; })()`);
    }
    await page.click("#go");
  };
  await form("cue-editor", {});
  assert.match(await page.text("#notice"), /必須の欄/);
  await form("cue-editor", {timing: "0/none.json", out: "0/again"});
  await until(() => page.run(`document.querySelector(".job .failed")`).then(Boolean), "失敗の表示");
  const text = await page.text(".job");
  assert.match(text, /次にすること/);
  assert.match(text, /FILE_NOT_FOUND/);

  writeFileSync(join(work, "long.json"), JSON.stringify([{text: "A", glyphs: [0], stop: 900}]));
  await form("cue-movie", {timing: "0/long.json", base: "0/face.png", silent: true, out: "0/movie"});
  await until(() => page.run(`document.querySelector(".job pre")?.textContent.includes("コマ")`), "進捗", 40000);
  await page.run(`[...document.querySelectorAll(".job button")].find(x => x.textContent === "中止").click()`);
  await until(() => page.run(`document.querySelector(".job .status").textContent === "中止しました"`), "中止", 20000);
  assert.ok(!readdirSync(work).some(name => name === "movie" || name.startsWith(".render-")));
  assert.deepEqual(page.problems, []);
});

test("another site cannot operate the workbench, and quitting ends the program", {skip, timeout: 60000}, async () => {
  const origin = new URL(url).origin;
  const site = createServer((_, reply) => { reply.setHeader("Content-Type", "text/html"); reply.end("<!doctype html><title>x</title>"); });
  await new Promise(resolve => { site.listen(0, "127.0.0.1", () => resolve(null)); });
  try {
    const page = await app.page();
    const {port} = /** @type {import("node:net").AddressInfo} */ (site.address());
    await page.open(`http://127.0.0.1:${port}/`);
    const attempt = options => page.run(`fetch(${JSON.stringify(origin + "/api/quit")}, ${JSON.stringify(options)}).then(r => "read " + r.status, () => "blocked")`);
    assert.equal(await attempt({method: "POST", body: "{}"}), "blocked");
    assert.equal(await attempt({method: "POST", mode: "no-cors", body: "{}"}), "read 0");
    assert.equal(await attempt({method: "POST", headers: {"X-Orpheus-Key": "x"}, body: "{}"}), "blocked");
  } finally {
    site.close();
    site.closeAllConnections();
  }
  assert.equal(bench.exitCode, null);
  const page = await app.page();
  await shell(page);
  await page.click("#quit");
  await until(() => bench.exitCode !== null, "終了");
  assert.equal(bench.exitCode, 0, errors);
});
