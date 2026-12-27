// The workbench in a real browser: edit, keep versions, preview, run a command, stop it, and quit.
import {after, before, test} from "node:test";
import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {createServer} from "node:http";
import {copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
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
  // The motion comparison with the least data it draws. Its movie is any clip.
  const pair = {"knee.L": [[5, 5], [6, 5], [7, 5]]}, spot = {n: 3, median: 1, maximum: 1, peak_frame: 0};
  const data = {beats: null, frames: 3, first: 0, fps: 24, pixels: [10, 10], model: {pixels: [10, 10], first_frame: 0}, step: 1, stage: "actor",
    input: "f".repeat(64), review: [], movie: {size: [256, 144], panel: [128, 144], top: 0, images: [[128, 128], [128, 128]], right: "render"},
    tracks: [pair, pair], charts: {"knee.L · B%": [[1, 1, 1]]},
    report: {events: [], calibration: {used: [0], reference: {body_px: 1}, model: {body_px: 1}}, leg_root: "hip",
      positions_pct: {"knee.L": spot}, angles_deg: {}, sensitivity: null}};
  mkdirSync(join(work, "motion"));
  const template = readFileSync(new URL("../../../tools/terpsichore/src/terpsichore/comparison.html", import.meta.url), "utf8");
  writeFileSync(join(work, "motion/comparison.html"), template.replace("__COMPARISON__", JSON.stringify(data)));
  copyFileSync(join(work, "song", readdirSync(join(work, "song")).find(name => name.endsWith(".mp4"))), join(work, "motion/comparison.mp4"));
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

const input = (page, selector) => page.run(`document.querySelector(${JSON.stringify(selector)}).value`, frame);
const later = (page, times = 1) => page.run(`for (let i = 0; i < ${times}; i++) document.querySelector("#later").click()`, frame);
const linked = page => until(() => page.run(`document.documentElement.dataset.workbench === "true"`, frame).catch(() => false), "枠との接続");
const kept = folder => edits().filter(name => name.startsWith(folder)).length;

test("an edit made just before another page or version is opened is never lost", {skip, timeout: 120000}, async () => {
  const page = await app.page();
  await shell(page);
  await openCard(page, "editor/edit.html");
  await linked(page);
  await later(page, 3);
  const first = await input(page, "#seconds");
  // At once, without waiting for the autosave: the same page, another page, and an older version.
  await openCard(page, "editor/edit.html");
  await linked(page);
  await until(async () => await input(page, "#seconds") === first, "直前の編集");
  await later(page);
  const second = await input(page, "#seconds");
  assert.notEqual(second, first);
  await openCard(page, "board.html");
  await until(async () => /board/.test(await page.text("#deskPath")), "板の画面");
  const editor = kept("editor"), others = edits().length - editor;
  await page.run(`document.querySelector("button").click()`, frame);
  await until(() => edits().length - kept("editor") === others + 1, "板の保存");
  assert.equal(kept("editor"), editor, "板の保存は、前の画面のフォルダーへ入らない");
  // Anything that still arrives from the page before is refused in words, and saved nowhere.
  const all = edits().length;
  await page.run(`parent.postMessage({orpheus: "page", type: "save", id: 9, view: "x".repeat(24), name: "late.json", text: "{}"}, "*")`, frame);
  await until(() => page.run(`document.querySelector("#notice").textContent.includes("前の画面の内容は保存していません")`), "断りの知らせ");
  assert.equal(edits().length, all);

  await openCard(page, "editor/edit.html");
  await linked(page);
  await until(async () => await input(page, "#seconds") === second, "切り替える直前の編集");
  await later(page);
  const third = await input(page, "#seconds");
  await page.run(`document.querySelector("#versions button:last-child").click()`);
  await until(async () => await input(page, "#seconds").catch(() => third) !== third, "古い版");
  const files = edits().map(name => readFileSync(join(work, "orpheus-edits", name), "utf8"));
  assert.ok(files.some(text => text.includes(String(Number(Number(third).toFixed(6))))), "版を開く直前の編集も版に残る");
  assert.deepEqual(page.dialogs, []);
  assert.deepEqual(page.problems, []);
});

test("a slow autosave never replaces a newer edit", {skip, timeout: 90000}, async () => {
  const page = await app.page();
  await shell(page);
  await openCard(page, "editor/edit.html");
  await linked(page);
  // The first autosave reaches the server only when it is released. The others go through at once.
  await page.run(`(() => { const real = window.fetch; window.asked = window.answered = 0;
    window.fetch = async (path, options) => {
      if (path !== "/api/edit") return real(path, options);
      if (++window.asked === 1) await new Promise(resolve => { window.release = resolve; });
      try { return await real(path, options); } finally { window.answered++; } }; })()`);
  await later(page);
  const first = await input(page, "#seconds");
  await until(() => page.run(`Boolean(window.release)`), "遅い保存");
  for (let i = 0; i < 2; i++) {
    await later(page);
    await new Promise(resolve => setTimeout(resolve, 900));
  }
  const newest = await input(page, "#seconds");
  assert.notEqual(newest, first);
  assert.equal(await page.text("#saved"), "保存しています", "残せるまでは、保存したと言わない");
  await page.run(`release()`);
  await until(() => page.run(`document.querySelector("#saved").textContent === "自動で保存しました" && asked === answered`), "自動保存");
  await openCard(page, "editor/edit.html");
  await linked(page);
  await until(async () => await input(page, "#seconds") === newest, "最後の編集");
  // Give the time back, so the tests after this one do not run into the end of the sound.
  const count = kept("editor");
  await page.run(`for (let i = 0; i < 3; i++) document.querySelector("#earlier").click()`, frame);
  await until(() => kept("editor") > count, "戻した後の保存");
  assert.deepEqual(page.dialogs, []);
  assert.deepEqual(page.problems, []);
});

test("staying on a page keeps it saving, and a half typed value is asked about", {skip, timeout: 120000}, async () => {
  const page = await app.page();
  await shell(page);
  await openCard(page, "editor/edit.html");
  await linked(page);
  const address = await page.run(`document.querySelector("#frame").src`);
  const saves = async () => {
    const before = await input(page, "#seconds"), count = kept("editor");
    await later(page);
    await until(() => kept("editor") > count, "残った後の自動保存");
    assert.notEqual(await input(page, "#seconds"), before);
  };
  // The question of the workbench: a typed value that is not applied yet.
  page.accept = false;
  await page.run(`(() => { const el = document.querySelector("#seconds"); el.value = "0.5"; el.dispatchEvent(new Event("input", {bubbles: true})); })()`, frame);
  await page.run(`[...document.querySelectorAll(".card")].find(x => x.textContent.includes("board.html")).click()`);
  await until(() => page.dialogs.length === 1, "確かめの窓");
  assert.match(page.dialogs[0], /捨てて別の画面/);
  await page.click("#quit");
  await until(() => page.dialogs.length === 2, "終了の確かめ");
  assert.match(page.dialogs[1], /捨てて終了/);
  assert.equal(bench.exitCode, null);
  assert.equal(await page.run(`document.querySelector("#frame").src`), address);
  await page.type("#pBase", "0/face.png");
  await page.click("#pRun");
  await until(() => page.run(`document.querySelector("#notice").textContent.includes("反映していない入力")`), "試写の断り");
  await page.run(`document.querySelector("#revert").click()`, frame);
  await saves();
  // The browser's own question, when the page objects only at the last moment.
  await page.run(`window.addEventListener("beforeunload", event => { if (event.isTrusted) event.preventDefault(); }); document.querySelector("#later").focus()`, frame);
  await page.run(`[...document.querySelectorAll(".card")].find(x => x.textContent.includes("board.html")).click()`);
  await until(() => page.dialogs.length === 3, "ブラウザの確かめ");
  await saves();
  assert.match(await page.text("#deskPath"), /editor\/edit\.html$/);
  // Agreeing once is enough.
  page.accept = true;
  await page.run(`(() => { const el = document.querySelector("#seconds"); el.value = "0.5"; el.dispatchEvent(new Event("input", {bubbles: true})); })()`, frame);
  await openCard(page, "board.html");
  await until(async () => /board\.html$/.test(await page.text("#deskPath")), "別の画面");
  assert.equal(page.dialogs.length, 4);
  assert.deepEqual(page.problems, []);
});

test("the motion comparison plays here, and asks before unsaved points are lost", {skip, timeout: 60000}, async () => {
  const page = await app.page();
  await shell(page);
  await openCard(page, "motion/comparison.html");
  await until(() => page.run(`document.querySelector("video").readyState >= 1 && !document.querySelector("#edit").hidden`, frame), "比較の動画");
  const mark = () => page.run(`(() => { document.querySelector("#edit").open = true; document.querySelector("#hide").click(); })()`, frame);
  await until(async () => { await mark(); return page.run(`!document.querySelector("#keep").hidden`, frame); }, "残せない知らせ");
  page.accept = false;
  const leave = () => page.run(`[...document.querySelectorAll(".card")].find(x => x.textContent.includes("board.html")).click()`);
  await leave();
  await until(() => page.dialogs.length === 1, "確かめの窓");
  // A save that the workbench refuses leaves the points unsaved.
  const save = () => page.run(`document.querySelector("#export").click()`, frame);
  await page.run(`window.realFetch = window.fetch; window.fetch = (path, options) => path === "/api/save" ?
    Promise.resolve(new Response(JSON.stringify({ok: false, error: {message: "保存の断り"}}))) : realFetch(path, options)`);
  await save();
  await until(() => page.run(`document.querySelector("#notice").textContent.includes("保存の断り")`), "失敗の知らせ");
  await leave();
  await until(() => page.dialogs.length === 2, "失敗した後の確かめ");
  // So does a point that changes while the save is on its way.
  await page.run(`window.fetch = async (path, options) => {
    if (path === "/api/save") await new Promise(resolve => { window.release = resolve; });
    return realFetch(path, options); }`);
  await save();
  await until(() => page.run(`Boolean(window.release)`), "保存の途中");
  await page.run(`document.querySelector("#next").click()`, frame);
  await until(() => page.run(`!document.querySelector("video").seeking`, frame), "次のコマ");
  await mark();
  await page.run(`release()`);
  await until(() => edits().some(name => /edits\.0001\.csv$/.test(name)), "途中の点の保存");
  await leave();
  await until(() => page.dialogs.length === 3, "保存の途中で直した後の確かめ");
  await page.run(`window.fetch = realFetch`);
  await save();
  // Leaving at once waits for the answer instead of asking.
  await leave();
  await until(() => edits().some(name => /edits\.0002\.csv$/.test(name)), "点の保存");
  await until(async () => /board\.html$/.test(await page.text("#deskPath")), "保存した後の切り替え");
  assert.equal(page.dialogs.length, 3);
  assert.deepEqual(page.problems, []);
});

test("points replaced by another tab are not safe to close until a file holds them", {skip, timeout: 60000}, async () => {
  const path = pathToFileURL(join(work, "motion/comparison.html")).href;
  const page = await app.page();
  await page.open(path);
  const asks = () => page.run(`!window.dispatchEvent(new Event("beforeunload", {cancelable: true}))`);
  const replace = () => page.run(`(() => { const key = Object.keys(localStorage).find(k => k.includes("${"f".repeat(64)}"));
    window.dispatchEvent(new StorageEvent("storage", {key, oldValue: "x", newValue: JSON.stringify({version: 1, state: []})})); })()`);
  // The page shows #edit and starts its first seek at the same moment, and #hide ignores a click until that seek is done.
  await until(() => page.run(`document.querySelector("video").readyState >= 1 && !document.querySelector("#edit").hidden
    && !document.querySelector("video").seeking`), "比較の動画");
  await page.run(`(() => { document.querySelector("#edit").open = true; document.querySelector("#hide").click(); })()`);
  assert.equal(await asks(), false);
  await replace();
  assert.equal(await asks(), true);
  await page.run(`HTMLAnchorElement.prototype.click = () => {}; document.querySelector("#export").click()`);
  assert.equal(await asks(), false);
  await replace();
  assert.equal(await asks(), false);
  await page.run("localStorage.clear()");
  assert.deepEqual(page.problems, []);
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
  const text = await page.run(`document.querySelector(".job:has(.failed)").textContent`);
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
