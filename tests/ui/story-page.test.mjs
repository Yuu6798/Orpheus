import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {at, clipHeld, clipTime, editing, fingerprint, history, player, shelf} from "../../src/mv_pipeline/story/page.mjs";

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

test("a write that cannot succeed leaves the edits of other versions", () => {
  const storage = new Storage(400);
  for (const name of ["a", "b"]) shelf(storage, "k", name).write("x".repeat(80));
  assert.throws(() => shelf(storage, "k", "c").write("x".repeat(500)), /full/);
  assert.ok(shelf(storage, "k", "a").read() && shelf(storage, "k", "b").read());
});

test("typing that ends where it began leaves nothing to undo", () => {
  const steps = history("");
  steps.record("a", "take:1");
  steps.record("", "take:1");
  assert.equal(steps.canUndo, false);
  assert.equal(steps.undo(), null);
});

function desk(t, storage, changes = {}) {
  globalThis.window = /** @type {any} */ (Object.assign(new EventTarget(), {localStorage: storage}));
  t.after(() => { delete globalThis.window; });
  const seen = {state: [], notices: []};
  const edits = editing({kind: "k", input: "v", initial: [], empty: v => !v.length, adopt: v => { seen.state = v; }, changed() {},
    notice: (message, bad) => seen.notices.push([message, Boolean(bad)]), ...changes});
  return {edits, seen};
}

test("damaged or blocked kept edits do not stop the page, and are said out loud", t => {
  const storage = new Storage();
  storage.setItem("orpheus-edit:k:v", "{broken");
  const first = desk(t, storage);
  first.edits.restore();
  assert.match(first.seen.notices[0][0], /読めなかった/);
  storage.setItem("orpheus-edit:k:v", "{broken");
  storage.removeItem = () => { throw new Error("blocked"); };
  const second = desk(t, storage);
  second.edits.restore();
  assert.equal(second.seen.notices.length, 1);
});

test("an edit that cannot be kept warns, and closing the page asks", t => {
  const {edits, seen} = desk(t, new Storage(10));
  const close = () => { const e = new Event("beforeunload", {cancelable: true}); window.dispatchEvent(e); return e.defaultPrevented; };
  assert.equal(close(), false);
  edits.record([1]);
  assert.match(seen.notices[0][0], /残せません/);
  assert.equal(close(), true);
});

test("another tab with the same version is reported", t => {
  const {seen} = desk(t, new Storage());
  const tell = key => window.dispatchEvent(Object.assign(new Event("storage"), {key, oldValue: null, newValue: "x"}));
  tell("orpheus-edit:k:other");
  assert.equal(seen.notices.length, 0);
  tell("orpheus-edit:k:v");
  assert.match(seen.notices[0][0], /別のタブ/);
});

test("edits replaced by another tab are not safe to close until they are kept again", t => {
  const storage = new Storage(), {edits, seen} = desk(t, storage);
  const close = () => { const e = new Event("beforeunload", {cancelable: true}); window.dispatchEvent(e); return e.defaultPrevented; };
  const other = state => window.dispatchEvent(Object.assign(new Event("storage"),
    {key: "orpheus-edit:k:v", oldValue: "y", newValue: state && JSON.stringify({version: 1, state})}));
  other([9]);
  assert.equal(close(), false);                        // nothing of this tab to lose
  edits.record([1]);
  other([1]);
  assert.deepEqual([close(), seen.notices.length], [false, 1]);   // the same edits are still there
  other([2]);
  assert.deepEqual([close(), seen.notices.length], [true, 2]);
  edits.record([1, 3]);
  assert.equal(close(), false);
  other(null);
  assert.equal(close(), true);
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

test("a clip stops at the last frame of its chosen range", () => {
  const range = {mode: "video", fit: "hold", start: 6, end: 20, step: 0.5, source_fps: 10};
  assert.deepEqual([0, 25, 26, 500].map((local) => clipHeld(range, local)), [false, false, true, true]);
  assert.equal(clipHeld({...range, fit: "loop"}, 500), false);
  assert.equal(clipHeld({...range, mode: "still"}, 0), true);
});

test("the fingerprint is the SHA-256 of the bytes", async () => {
  assert.equal(await fingerprint(new Blob(["abc"])), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

function stage() {
  const element = () => Object.assign(new EventTarget(), {value: "", textContent: "", max: "", step: ""});
  const audio = Object.assign(element(), {currentTime: 0, ended: false, src: "", plays: 0, paused: true, late: [], slow: false,
    refuse(_reason) {},
    play() { this.plays++; this.paused = false; return new Promise((resolve, reject) => { this.refuse = reject; if (!this.slow) resolve(); }); },
    // A browser sends the event later, and refuses the play request that had not started yet.
    pause() { if (!this.paused) this.late.push(new Event("pause")); this.paused = true; this.refuse(new Error("interrupted")); }});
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

test("starting another excerpt while sound plays is not undone by the late pause", async t => {
  globalThis.requestAnimationFrame = () => 0;
  globalThis.cancelAnimationFrame = () => {};
  t.after(() => { delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; });
  const parts = stage(), {audio} = parts;
  const play = player({...parts, seconds: 10, tick() {}});
  play.use("blob:x");
  await play.play(1, 2);
  await play.play(5, 6);
  assert.equal(audio.late.length, 1);
  audio.dispatchEvent(audio.late.pop());
  assert.deepEqual([play.playing, play.now()], [true, 5]);
  // The first request is still waiting when the second one replaces it.
  audio.slow = true;
  const first = play.play(3, 4);
  audio.slow = false;
  await Promise.all([first, play.play(7, 8)]);
  assert.deepEqual([play.playing, play.now()], [true, 7]);
  // A pause from outside, such as a media key, still stops the page.
  audio.pause();
  audio.dispatchEvent(audio.late.pop());
  assert.equal(play.playing, false);
});

test("sound that cannot be decoded goes back to the silent clock and says so", t => {
  globalThis.requestAnimationFrame = () => 0;
  globalThis.cancelAnimationFrame = () => {};
  t.after(() => { delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame; });
  const parts = stage();
  let failures = 0;
  const play = player({...parts, seconds: 10, tick() {}, failed: () => failures++});
  play.stop(4);
  play.use("blob:bad");
  parts.audio.currentTime = 0;
  parts.audio.dispatchEvent(new Event("error"));
  assert.deepEqual([failures, play.now(), play.playing], [1, 4, false]);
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
