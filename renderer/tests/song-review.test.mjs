import assert from "node:assert/strict";
import test from "node:test";
import { advance, atTime, clock, problems, saveData } from "../../src/mv_pipeline/song_review.mjs";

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
