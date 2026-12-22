import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {at, clipTime, fingerprint, history, player, shelf} from "../../src/mv_pipeline/story/page.mjs";

class Storage {
  constructor(limit = Infinity) { this.map = new Map(); this.limit = limit; }
  get length() { return this.map.size; }
  key(i) { return [...this.map.keys()][i] ?? null; }
  getItem(key) { return this.map.get(key) ?? null; }
  removeItem(key) { this.map.delete(key); }
  setItem(key, value) {
    const used = [...this.map].reduce((sum, [name, text]) => sum + (name === key ? 0 : text.length), 0);
    if (used + value.length > this.limit) throw new Error("full");
    this.map.set(key, value);
  }
}

test("undo and redo walk the same states, and a new edit drops the redo branch", () => {
  const steps = history([]);
  assert.equal(steps.record([]), false);
  steps.record(["a"]);
  steps.record(["a", "b"]);
  assert.deepEqual([steps.undo(), steps.undo(), steps.undo()], [["a"], [], null]);
  assert.deepEqual(steps.redo(), ["a"]);
  steps.record(["c"]);
  assert.equal(steps.canRedo, false);
  assert.deepEqual(steps.undo(), ["a"]);
});

test("typing in one field is one step, and another field starts a new one", () => {
  const steps = history("");
  for (const text of ["t", "ta", "tak"]) steps.record(text, "take:1");
  steps.record("take2", "take:2");
  assert.deepEqual([steps.undo(), steps.undo(), steps.undo()], ["tak", "", null]);
  // After an undo the same field starts a new step, so the state just reached is not lost.
  steps.record("x", "take:1");
  assert.equal(steps.undo(), "");
});

test("the number of steps is bounded", () => {
  const steps = history(0, 5);
  for (let i = 1; i < 20; i++) steps.record(i);
  let count = 0;
  while (steps.undo() !== null) count++;
  assert.equal(count, 5);
});

test("kept edits belong to one input and hold only the state", () => {
  const storage = new Storage();
  shelf(storage, "story-review", "one").write([{id: "s1"}]);
  assert.equal(shelf(storage, "story-review", "two").read(), null);
  assert.equal(shelf(storage, "story-kanji", "one").read(), null);
  assert.deepEqual(shelf(storage, "story-review", "one").read().state, [{id: "s1"}]);
  assert.deepEqual(Object.keys(JSON.parse(storage.getItem(storage.key(0)))), ["version", "saved", "state"]);
  shelf(storage, "story-review", "one").clear();
  assert.equal(storage.length, 0);
});

test("old kept edits make room, and unrelated entries stay", () => {
  const storage = new Storage();
  storage.setItem("other", "x");
  for (let i = 0; i < 40; i++) {
    storage.setItem(`orpheus-edit:k:${i}`, JSON.stringify({version: 1, saved: String(i).padStart(3, "0"), state: i}));
  }
  shelf(storage, "k", "new").write(1);
  assert.equal(storage.length, 31);
  assert.equal(storage.getItem("orpheus-edit:k:9"), null);
  assert.ok(storage.getItem("orpheus-edit:k:39") && storage.getItem("other"));
  const small = new Storage(400);
  for (const name of ["a", "b", "c"]) shelf(small, "k", name).write("x".repeat(100));
  assert.ok(shelf(small, "k", "c").read() && !shelf(small, "k", "a").read());
  assert.throws(() => shelf(small, "k", "d").write("x".repeat(500)), /full/);
});

test("a frame belongs to one cut", () => {
  const spans = [{id: "a", start: 0, end: 10}, {id: "b", start: 10, end: 20}];
  assert.deepEqual([at(spans, 9).id, at(spans, 10).id, at(spans, 20)], ["a", "b", null]);
});

test("clip time follows speed, hold, loop and still", () => {
  const range = {mode: "video", fit: "hold", start: 6, end: 20, step: 0.5, source_fps: 10};
  assert.equal(clipTime(range, 0, 50), 0.65);
  assert.equal(clipTime(range, 5, 50), 0.85);
  assert.equal(clipTime(range, 500, 50), 1.95);
  assert.equal(clipTime({...range, fit: "loop", step: 1, crossfade_frames: 2}, 13, 50), 0.75);
  // A loop that reaches the end of the file cannot use its last frame.
  assert.equal(clipTime({...range, fit: "loop", step: 1, end: 50}, 43, 50), 0.65);
  assert.equal(clipTime({...range, mode: "still"}, 9, 50), 0.65);
});

test("the fingerprint is the SHA-256 of the bytes", async () => {
  assert.equal(await fingerprint(new Blob(["abc"])), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

function stage() {
  const element = () => Object.assign(new EventTarget(), {value: "", textContent: "", max: "", step: ""});
  const audio = Object.assign(element(), {currentTime: 0, ended: false, src: "", plays: 0,
    play() { this.plays++; return Promise.resolve(); }, pause() {}});
  return {audio, button: element(), slider: element()};
}

test("the silent clock stops at the end of a cut, and sound takes over the clock", async t => {
  let clock = 0;
  const waiting = [];
  t.mock.method(performance, "now", () => clock);
  globalThis.requestAnimationFrame = run => waiting.push(run);
  globalThis.cancelAnimationFrame = () => { waiting.length = 0; };
  t.after(() => { delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; });
  const parts = stage(), seen = [];
  const play = player({...parts, seconds: 10, tick: (time, playing) => seen.push([time, playing])});
  await play.play(2, 3);
  clock = 500;
  waiting.shift()();
  assert.deepEqual(seen.at(-1), [2.5, true]);
  clock = 1700;
  waiting.shift()();
  assert.deepEqual(seen.at(-1), [3, false]);
  assert.equal(parts.button.textContent, "再生");
  play.use("blob:x");
  assert.equal(parts.audio.currentTime, 3);
  await play.play();
  parts.audio.currentTime = 4.25;
  waiting.shift()();
  assert.deepEqual(seen.at(-1), [4.25, true]);
  assert.equal(parts.audio.plays, 1);
  parts.slider.value = "7.5";
  parts.slider.dispatchEvent(new Event("input"));
  assert.deepEqual(seen.at(-1), [7.5, false]);
});

test("both pages take the shared script and allow no outside source", () => {
  for (const name of ["review", "kanji"]) {
    const page = readFileSync(new URL(`../../src/mv_pipeline/story/${name}.html`, import.meta.url), "utf8");
    assert.equal(page.split("/* PAGE_TOOLS */").length, 2);
    assert.match(page, /default-src 'none'/);
    assert.match(page, /media-src blob:;/);
    assert.doesNotMatch(page, /https?:/);
  }
});
