import assert from "node:assert/strict";
import test from "node:test";
import { advance, atTime, clock, frame, loadTimings, problems, saveData, seekTime, tapRows } from "../../src/mv_pipeline/ui/song_review.mjs";

const sample = () => [
  {id: "lyric-001", text: "one", start_s: 0.18, end_s: 1},
  {id: "lyric-002", text: "one", start_s: 1, end_s: 2.3},
];

test("lyric review follows the program's floor/ceil spans, including a blank frame", () => {
  const rows = sample();
  assert.deepEqual(problems(rows, 24, 2.3), ["", ""]);
  assert.equal(atTime(rows, 3 / 24, 24), -1);
  assert.equal(atTime(rows, 4 / 24, 24), 0);
  assert.equal(atTime(rows, 22 / 24, 24), 0);
  assert.equal(atTime(rows, 23 / 24, 24), -1);
  assert.equal(atTime(rows, 1, 24), 1);
  assert.equal(atTime(rows, 56 / 24, 24), -1);
});

test("one click moves exactly one displayed frame, even for a fractional source timestamp", () => {
  assert.equal(advance(.49, 1, 24, 10), 12/24);
  assert.equal(advance(.49, -1, 24, 10, true), 11/24);
  assert.equal(advance(0, -1, 24, 10), 0);
  assert.equal(advance(2.3, 1, 24, 2.3), 2.3);
  assert.equal(clock(59.999), "01:00.00");
  assert.equal(clock(60.125, true), "01:00.125");
  assert.equal(clock(null), "––:––");
});

test("save blocks impossible lines and tolerates repeated lyrics with distinct times", () => {
  for (const edit of [
    {text: " "}, {text: "\na"}, {text: "a".repeat(181)}, {text: "-->"},
    {start_s: null}, {start_s: -1}, {end_s: Infinity}, {end_s: .18}, {end_s: 1.1},
    {start_s: .97},
  ]) {
    const rows = sample();
    Object.assign(rows[0], edit);
    assert.ok(problems(rows, 24, 2.3)[0]);
  }
  const rows = sample();
  rows[1].text = "  空  を  ";
  const result = saveData({audio_sha256: "digest", state: "stub"}, rows);
  assert.deepEqual(result, {audio_sha256: "digest", lyrics: [sample()[0], {...sample()[1], text: "空  を"}]});
  assert.equal(rows[1].text, "  空  を  ");
});

const onset = time => ({kind: "start", time});
const stop = time => ({kind: "end", time});

test("recording sets only timing, preserves fractional onsets, and reserves a blank frame", () => {
  const rows = sample();
  const marks = [onset(0.12), onset(1.291)];
  const {captured, open, complete} = tapRows(rows, marks, 24, 2.3);
  assert.deepEqual(captured, [
    {...rows[0], start_s: .12, end_s: 29 / 24},
    {...rows[1], start_s: 1.291, end_s: 2.3},
  ]);
  assert.deepEqual(rows, sample());
  assert.ok(complete && open);
  assert.deepEqual(problems(captured, 24, 2.3), ["", ""]);
  assert.equal(atTime(captured, 29 / 24, 24), -1);
  assert.equal(atTime(captured, 30 / 24, 24), 1);
});

test("an intentional instrumental gap and an early final stop survive editing and export", () => {
  const marks = [onset(0), stop(.6), onset(1.4), stop(2)];
  const take = tapRows(sample(), marks, 24, 2.3);
  assert.ok(take.complete && !take.open);
  assert.equal(take.captured[0].end_s, .6);
  assert.equal(take.captured[1].end_s, 2);
  assert.equal(atTime(take.captured, .8, 24), -1);
  assert.deepEqual(saveData({audio_sha256: "same"}, take.captured), {audio_sha256: "same", lyrics: take.captured});
  const undo = tapRows(sample(), marks.slice(0, 2), 24, 2.3);
  assert.ok(!undo.complete && !undo.open);
  const first = tapRows(sample(), marks.slice(0, 1), 24, 2.3);
  assert.equal(first.captured[0].end_s, null);
  assert.ok(!first.complete && first.open);
  assert.ok(!tapRows(sample(), [], 24, 2.3).open);
});

test("tap recording rejects bad marks without changing the source or the recorded sequence", () => {
  const rows = sample();
  for (const marks of [
    [onset(NaN)], [onset(-1)], [onset(2.3)], [onset(4)], [stop(1)],
    [onset(.5), stop(.4)], [onset(0), stop(0)], [onset(0), stop(1), stop(2)],
    [onset(.5), onset(.54)], [onset(.2), stop(1), onset(.8)],
    [onset(.1), onset(1), onset(2)], [{kind: "other", time: 0}],
  ]) {
    const original = marks.map(m => ({...m}));
    assert.throws(() => tapRows(rows, marks, 24, 2.3));
    assert.deepEqual(marks, original);
    assert.deepEqual(rows, sample());
  }
  const single = tapRows([rows[0]], [onset(2.29)], 24, 2.3);
  assert.deepEqual(problems(single.captured, 24, 2.3), [""]);
});

const project = {audio_sha256: "a".repeat(64), fps: 24, duration: 2.3, lyrics: sample()};
const asFile = content => new Blob([JSON.stringify(content)]);

test("reopening a saved timing sheet restores text and full precision but no outside properties", async () => {
  const edits = sample();
  edits[0].start_s = 5 / 24;
  edits[1].text = "<em>青い🪼</em>";
  const data = saveData(project, edits);
  const other = {...data, video: "elsewhere", state: "confirmed", lyrics: data.lyrics.map(row => ({...row, extra: true}))};
  const opened = await loadTimings(project, new Blob(["\ufeff", JSON.stringify(other)]));
  assert.deepEqual(opened, edits);
  assert.deepEqual(saveData(project, opened), data);
  assert.deepEqual(project.lyrics, sample());
});

test("reopening rejects incompatible cues and unreadable or oversized files before replacing edits", async () => {
  for (const invalid of [
    null, [], {lyrics: sample()}, {...project, audio_sha256: "b".repeat(64)},
    {...project, lyrics: sample().reverse()}, {...project, lyrics: [null, sample()[1]]},
    {...project, lyrics: sample().slice(1)}, {...project, lyrics: null},
  ]) await assert.rejects(loadTimings(project, asFile(invalid)));
  for (const invalid of [
    {text: 3}, {text: "a\u2028b"}, {text: "\ud900"}, {start_s: null}, {start_s: ".23"},
    {start_s: .99}, {end_s: 1.5}, {start_s: 0, end_s: 1e-14},
  ]) {
    const lyrics = sample();
    Object.assign(lyrics[0], invalid);
    await assert.rejects(loadTimings(project, asFile({...project, lyrics})), /1行目/);
  }
  await assert.rejects(loadTimings(project, new Blob(["{"])), /JSON/);
  await assert.rejects(loadTimings(project, new Blob([Uint8Array.of(255)])), /UTF-8/);
  await assert.rejects(loadTimings(project, {size: 1e9}), /大きすぎる/);
  assert.deepEqual(project.lyrics, sample());
});

test("a media seek truncated to microseconds still lands on the selected start frame", () => {
  const truncate = time => Math.floor(time * 1e6) / 1e6;
  assert.equal(frame(truncate(29 / 24), 24), 28);
  for (const fps of [12, 24, 25, 30, 60]) {
    for (let n = 0; n < 3600; n++) {
      const start = n / fps;
      const seek = seekTime(start, fps, 300);
      assert.equal(frame(truncate(seek), fps), n);
      assert.ok(seek >= start && seek - start < 1.1e-6);
    }
  }
  assert.equal(seekTime(1.18, 24, 3), 1.18);
  assert.equal(seekTime(4, 24, 3), 3);
  assert.equal(seekTime(-1, 24, 3), 0);
});
