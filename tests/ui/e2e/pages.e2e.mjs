// The self-contained pages, opened as local files in a real browser.
import {after, before, test} from "node:test";
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {existsSync, mkdtempSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {launch, skipReason, until} from "./cdp.mjs";

const skip = skipReason();
const python = process.env.ORPHEUS_PYTHON ?? "python";
let work, made, app;

before(async () => {
  if (skip) return;
  work = mkdtempSync(join(tmpdir(), "orpheus-pages-"));
  const run = spawnSync(python, [fileURLToPath(new URL("fixture.py", import.meta.url)), work, "--song"], {encoding: "utf8", timeout: 240000});
  assert.equal(run.status, 0, run.stderr || String(run.error));
  made = JSON.parse(readFileSync(join(work, "ready.json"), "utf8"));
  app = await launch({downloads: work});
});

after(async () => {
  await app?.close();
  if (work) rmSync(work, {recursive: true, force: true, maxRetries: 20, retryDelay: 100});
});

async function open(path) {
  const page = await app.page();
  await page.open(pathToFileURL(path).href);
  return page;
}

const rows = page => page.run(`[...document.querySelectorAll("#notes .chip")].map(x => x.textContent)`);

test("edit notes, drag an edge, type words, undo, reopen and save in the cue editor", {skip, timeout: 60000}, async () => {
  const page = await open(made.editor);
  assert.deepEqual(await rows(page), ["hi0.250 – 0.490", "ra0.490 – 0.800", "ke0.800 – 1.160"]);

  // The line at 0.49 s belongs to hi and ra. Drag it by a tenth of a second.
  await page.click("#notes .chip:nth-child(2)");
  const box = await page.box("#wave");
  const x = t => box.x + t / 1.6 * box.width;
  await page.dragBy(x(0.49), box.y + box.height / 2, x(0.59) - x(0.49));
  let [hi, ra] = await rows(page);
  const edge = Number(hi.split(" – ")[1]);
  assert.ok(Math.abs(edge - 0.59) < 0.01, hi);
  assert.ok(ra.startsWith("ra" + edge.toFixed(3)), ra);
  assert.equal(await page.text("#words .chip:nth-child(2)"), "ら0.490 秒");
  // Past its neighbour it stops at the limit.
  await page.dragBy(x(edge), box.y + box.height / 2, x(1.5) - x(edge));
  assert.match((await rows(page))[1], /^ra0\.(79|80)\d – 0\.800$/);
  await page.key("z", "KeyZ", 2);
  await page.key("z", "KeyZ", 2);
  assert.equal((await rows(page))[1], "ra0.490 – 0.800");

  await page.click("#split");
  assert.equal((await rows(page)).length, 4);
  await page.click("#fuse");
  await page.click("#undo");
  await page.click("#undo");
  assert.equal((await rows(page)).length, 3);
  await page.type("#label", "Xx");
  await page.click("#rename");
  assert.equal(await page.run(`document.querySelector("#status").classList.contains("problem")`), true);
  await page.type("#label", "ro");
  await page.click("#rename");
  assert.match((await rows(page))[1], /^ro/);

  await page.type("#words-edit", "ひかり");
  await page.click("#set");                       // refused: other fields wait for their own button
  await page.click("#reword");
  assert.equal(await page.text("#phrase"), "ひかり");
  assert.deepEqual(await page.run(`[...document.querySelectorAll("#words .chip")].map(x => x.firstChild.data)`), ["ひ", "か", "り", "表示終了"]);

  // The unfinished edit survives closing the page, only for this input.
  await until(() => page.run(`localStorage.length === 1`), "控えの保存");
  await page.open(pathToFileURL(made.editor).href);
  assert.equal(await page.text("#phrase"), "ひかり");
  assert.match(await page.text("#status"), /残っていた編集/);
  await page.click("#undo");
  assert.equal(await page.text("#phrase"), "ひらけ");
  await page.click("#redo");

  await page.click("#save");
  const saved = join(work, "cues.edited.json");
  await until(() => existsSync(saved), "台本の保存");
  const [first] = JSON.parse(readFileSync(saved, "utf8"));
  assert.equal(first.text, "ひかり");
  assert.equal(first.mora[1][0], "ro");

  await page.click("#play");
  await until(() => page.run(`document.querySelector("audio").currentTime > 0.3`), "音の再生");
  assert.equal(await page.text("#play"), "一時停止");
  assert.deepEqual(page.problems, []);
});

test("zoom keeps the waveform usable and the page fits a phone", {skip, timeout: 30000}, async () => {
  const page = await open(made.editor);
  const ink = () => page.run(`(() => { const c = document.querySelector("#wave");
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let n = 0;
    for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return n; })()`);
  assert.ok(await ink() > 1000);
  for (let i = 0; i < 8; i++) await page.click("#zoomIn");
  assert.ok(await ink() > 1000);
  await page.click("#zoomAll");
  await page.send("Emulation.setDeviceMetricsOverride", {width: 375, height: 800, deviceScaleFactor: 2, mobile: true});
  assert.ok(await page.run(`document.documentElement.scrollWidth <= innerWidth`));
  assert.deepEqual(page.problems, []);
});

test("drag a lyric line, reopen the page, and save the times in the song review", {skip, timeout: 60000}, async () => {
  const page = await open(made.review);
  await until(() => page.run(`document.querySelector("video").readyState >= 1`), "動画の読み込み");
  const value = id => page.run(`Number(document.querySelector("${id}").value)`);
  const start = await value("#start");
  const box = await page.box("#detailWave");
  const view = await page.run(`(() => { const rows = JSON.parse(document.querySelector("#project").textContent).lyrics[0];
    const room = Math.max(.6, (rows.end_s - rows.start_s) * .35); const from = Math.max(0, rows.start_s - room);
    return {from, span: rows.end_s - rows.start_s + 2 * room}; })()`);
  const x = box.x + (start - view.from) / view.span * box.width;
  // A key pressed in the middle of the drag neither ends it nor moves it to another line.
  await page.dragBy(x, box.y + box.height / 2, 0.4 / view.span * box.width, () => page.key("k", "KeyK"));
  assert.ok(Math.abs(await value("#start") - start - 0.4) < 0.03, String(await value("#start")));
  await until(() => page.run(`localStorage.length >= 1`), "控えの保存");
  const kept = await value("#start");
  await page.open(pathToFileURL(made.review).href);
  assert.equal(await value("#start"), kept);
  await page.click("#undo");
  assert.equal(await value("#start"), start);
  await page.click("#redo");
  await page.click("#save");
  const saved = join(work, "timings.edited.json");
  await until(() => existsSync(saved), "時刻表の保存");
  assert.equal(JSON.parse(readFileSync(saved, "utf8")).lyrics[0].start_s, kept);
  assert.deepEqual(page.problems, []);
});

test("the pages made with ORPHEUS_LANG=en work and show only the lyrics in Japanese", {skip, timeout: 60000}, async () => {
  const run = spawnSync(python, [fileURLToPath(new URL("fixture.py", import.meta.url)), join(work, "en"), "--song"],
    {encoding: "utf8", timeout: 240000, env: {...process.env, ORPHEUS_LANG: "en"}});
  assert.equal(run.status, 0, run.stderr || String(run.error));
  for (const {path, act, expected} of [
    {path: join(work, "en/editor/edit.html"), act: "#split", expected: /Split the sound at the playhead/},
    {path: join(work, "en/song/review.html"), act: "[data-stamp=end_s][data-step='-1']", expected: /changed\. The text in the video is updated when you render again/}]) {
    // The tests before this one edited the same input, so their edits would come back.
    const page = await open(path);
    await page.run("localStorage.clear()");
    await page.open(pathToFileURL(path).href);
    if (act === "#split") await page.click("#notes .chip:nth-child(2)");
    await page.run(`document.querySelector("video, audio").currentTime = 0.6`);
    await until(() => page.run(`!document.querySelector("video, audio").seeking`), "再生位置");
    await page.click(act);
    await until(async () => expected.test(await page.run("document.body.innerText")), "英語の知らせ " + path);
    const lyrics = JSON.stringify(readFileSync(path, "utf8").match(/<script[^>]*json[^>]*>([\s\S]*?)<\/script>/)[1]);
    const other = await page.run(`(() => {
      const known = JSON.stringify(JSON.parse(${lyrics}));
      return document.body.innerText.split(/\\n/).filter(text => /[ぁ-んァ-ヶ一-龥]/.test(text))
        .flatMap(text => text.match(/[ぁ-んァ-ヶ一-龥]+/g)).filter(text => !known.includes(text));
    })()`);
    assert.deepEqual(other, []);
    assert.deepEqual(page.problems, []);
  }
});

test("two tabs with one kept edit warn each other, and a damaged copy does not stop the page", {skip, timeout: 60000}, async () => {
  const status = page => page.run("document.body.innerText");
  const first = await open(made.editor);
  const key = await first.run(`(() => { localStorage.clear(); return "orpheus-edit:cue-editor:" + JSON.parse(document.getElementById("model").textContent).input; })()`);
  const second = await open(made.editor);
  await first.click("#notes .chip:nth-child(2)");
  await first.click("#later");
  await until(() => first.run(`localStorage.getItem(${JSON.stringify(key)}) !== null`), "自動の控え");
  await until(async () => (await status(second)).includes("別のタブ"), "別のタブの知らせ");
  assert.ok(!(await status(first)).includes("別のタブ"));

  await first.run(`localStorage.setItem(${JSON.stringify(key)}, "{")`);
  const third = await open(made.editor);
  assert.match(await status(third), /残っていた編集を読めません/);
  assert.equal((await rows(third)).length, 3);
  await third.click("#notes .chip:nth-child(2)");
  await third.click("#later");
  await until(() => third.run(`JSON.parse(localStorage.getItem(${JSON.stringify(key)}).padEnd(2, "}"))?.version === 1`), "新しい控え");
  await third.run("localStorage.clear()");
  assert.deepEqual([...first.problems, ...second.problems, ...third.problems], []);
});
