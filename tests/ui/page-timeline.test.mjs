import test from "node:test";
import assert from "node:assert/strict";
import {fitted, nearest, panned, peakAt, reach, snapped, tickStep, zoomed} from "../../src/mv_pipeline/ui/page_timeline.mjs";
import {shelf} from "../../src/mv_pipeline/ui/page_keep.mjs";
import {draftRows} from "../../src/mv_pipeline/ui/song_review.mjs";

const limits = {start: 0, end: 10};

test("zoom keeps the time under the pointer and never leaves the song", () => {
  assert.deepEqual(zoomed({start: 2, end: 6}, 0.5, 3, limits), {start: 2.5, end: 4.5});
  assert.deepEqual(zoomed({start: 2, end: 6}, 100, 3, limits), limits);
  assert.deepEqual(panned({start: 2, end: 6}, 50, limits), {start: 6, end: 10});
  assert.deepEqual(panned({start: 2, end: 6}, -50, limits), {start: 0, end: 4});
  assert.equal(fitted({start: 3, end: 3}, limits).end, 3.05);
});

test("the later of two tied handles is grabbed, and only within reach", () => {
  const handles = [{time: 1, key: "a"}, {time: 2, key: "b"}, {time: 2, key: "c"}];
  assert.equal(nearest(handles, 1.95, 0.1).key, "c");
  assert.equal(nearest(handles, 1.5, 0.1), null);
  assert.equal(snapped(1.96, [1.9, 2, 3], 0.05), 2);
  assert.equal(snapped(1.7, [1.9, 2], 0.05), 1.7);
});

test("a drag past a limit stops at the limit instead of at the last sampled pointer", () => {
  const stopped = reach(1, 9, v => v < 1.75);
  assert.ok(stopped < 1.75 && stopped >= 1.748, String(stopped));
  assert.equal(reach(1, 1.5, v => v <= 1.75), 1.5);
  assert.equal(reach(1, 9, () => false), 1);
});

test("the waveform keeps short peaks at every zoom, and ticks stay apart", () => {
  const audio = {interval: 0.01, peaks: [0, 0, 100, 0, 7]};
  assert.equal(peakAt(audio, 0, 0.05), 100);
  assert.equal(peakAt(audio, 0.021, 0.0211), 100);
  assert.equal(peakAt(audio, 9, 10), 0);
  for (const [span, width] of [[0.05, 600], [3, 300], [600, 900], [9000, 300]]) {
    assert.ok(tickStep(span, width) / span * width >= 60);
  }
});

function memory(room = Infinity) {
  const cells = new Map();
  const size = () => [...cells].reduce((sum, [k, v]) => sum + k.length + v.length, 0);
  return {
    cells, get length() { return cells.size; }, key: i => [...cells.keys()][i] ?? null,
    getItem: k => cells.get(k) ?? null, removeItem: k => { cells.delete(k); },
    setItem(k, v) {
      if (size() - (cells.get(k)?.length ?? 0) + v.length + k.length > room) throw new Error("full");
      cells.set(k, v);
    },
  };
}

test("browser copies are separated by input and leave other pages' data alone", () => {
  const storage = memory();
  storage.setItem("someone-else", "1");
  const one = shelf(storage, "cue-editor", "a"), two = shelf(storage, "cue-editor", "b");
  one.write([1]);
  assert.equal(two.read(), null);
  assert.equal(shelf(storage, "song-review", "a").read(), null);
  assert.deepEqual(one.read().state, [1]);
  for (let i = 0; i < 40; i++) shelf(storage, "cue-editor", "x" + i).write(i);
  assert.equal(storage.length, 31);
  assert.equal(storage.getItem("someone-else"), "1");
  one.clear();
  assert.equal(one.read(), null);
});

test("a full browser store gives up the oldest copy, never the one being written", () => {
  const storage = memory(400);
  shelf(storage, "k", "old").write("x".repeat(120));
  shelf(storage, "k", "new").write("y".repeat(200));
  assert.equal(shelf(storage, "k", "old").read(), null);
  assert.equal(shelf(storage, "k", "new").read().state.length, 200);
  assert.throws(() => shelf(storage, "k", "new").write("z".repeat(900)));
  assert.equal(shelf(storage, "k", "new").read().state.length, 200);
});

test("a kept lyric draft may be unfinished, but must belong to the same song and rows", () => {
  const data = {audio_sha256: "s", lyrics: [{id: "l1", text: "a", start_s: 0, end_s: 1}]};
  const good = {audio_sha256: "s", lyrics: [{id: "l1", text: "", start_s: null, end_s: 1}]};
  assert.deepEqual(draftRows(data, good), good.lyrics);
  for (const bad of [null, {...good, audio_sha256: "t"}, {...good, lyrics: []}, {...good, lyrics: [{...good.lyrics[0], id: "l2"}]},
    {...good, lyrics: [{...good.lyrics[0], end_s: "1"}]}]) assert.throws(() => draftRows(data, bad));
});
