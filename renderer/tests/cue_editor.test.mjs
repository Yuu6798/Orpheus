import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {history, move, position, readTime, resume, section} from "../../src/mv_pipeline/cue_editor.mjs";

const original = JSON.parse(readFileSync(new URL("../../examples/lyric-motion/timing.json", import.meta.url), "utf8"));
const ra = {line: 1, kind: "mora", index: 1, end: false};
const so = {...ra, index: 0, end: true};
const sky = {line: 1, kind: "glyph", index: 0};
const stop = {line: 1, kind: "stop"};

test("change the shared so/ra boundary without changing either displayed character", () => {
  const next = move(original, ra, 1.6);
  assert.deepEqual(next[1].mora.slice(0, 2), [["so", 1.35, 1.6], ["ra", 1.6, 1.76]]);
  assert.deepEqual(next[1].glyphs, original[1].glyphs);
  assert.equal(readTime(original, ra), 1.54);
  assert.deepEqual(position(next[1], 1.59), {voice: 0, glyph: 0});
  assert.deepEqual(position(next[1], 1.6), {voice: 1, glyph: 0});
  assert.deepEqual(position(next[1], 1.76), {voice: 2, glyph: 1});
  assert.deepEqual(position(next[1], 2.4), {voice: -1, glyph: -1});
  assert.deepEqual(move(next, so, 1.54), original);
});

test("move character and stop only, keeping cue style, layout and pronunciation", () => {
  const next = move(move(original, sky, 1.76), stop, 2.22);
  assert.deepEqual(next[1], {...original[1], glyphs: [1.76, 1.76], stop: 2.22});
  assert.deepEqual(resume(original, JSON.parse(JSON.stringify(next))), next);
  assert.throws(() => move(next, sky, 1.77), /逆/);
  assert.throws(() => move(next, stop, 1.75), /終了/);
  for (const invalid of [NaN, Infinity, null, -1, "1", 86401]) {
    assert.throws(() => move(next, sky, invalid));
  }
});

test("shared boundaries can cross phrases, gaps stay independent", () => {
  const rows = [{mora: [["a", 0, 0.5]]}, {mora: [["n", 0.5, 0.8], ["Q", 0.9, 1]]}];
  const pick = {...ra, index: 0};
  assert.equal(move(rows, pick, 0.4)[0].mora[0][2], 0.4);
  assert.equal(move(rows, pick, 0.6, false)[0].mora[0][2], 0.5);
  assert.equal(move(rows, ra, 0.85)[1].mora[0][2], 0.8);
  assert.throws(() => move(rows, pick, 0.4, false), /重な/);
  assert.throws(() => move(rows, pick, 0), /長さ/);
  assert.throws(() => move(rows, ra, 0.799), /重な/);
  assert.throws(() => move(rows, ra, 1), /長さ/);
  assert.deepEqual(position(rows[1], 0.85), {voice: -1, glyph: -1});
  assert.equal(section(rows[0]).start, 0);
  assert.equal(section(rows[1]).end, 1.28);
});

test("support text-only end aliases and empty mora without adding fields", () => {
  const rows = [{text: "星", glyphs: [0.25], end: 2, mora: []}, {text: "光", glyphs: [1.6], end: 2.5}];
  const next = move(rows, stop, 3);
  assert.deepEqual(next[1], {text: "光", glyphs: [1.6], end: 3});
  assert.deepEqual(resume(rows, next), next);
  assert.equal(section(rows[0]).start, 0);
  assert.ok(Math.abs(section(rows[0]).end - 2.28) < 1e-9);
  assert.deepEqual(position(next[1], 2.5), {voice: -1, glyph: 0});
});

test("reject other scripts and edited style without affecting the checked source", () => {
  for (const edit of [
    x => x.reverse(),
    x => x.pop(),
    x => { x[1].mora[0][0] = "sa"; },
    x => { x[1].mora[0][2] = 1.66; },
    x => { x[1].glyphs[0] = null; },
    x => { x[1].glyphs.pop(); },
    x => { x[0].size[0] += 1; },
    x => { x[1].text = "海へ"; },
    x => { x[1].x += 1; },
    x => { x[1].extra = true; },
    x => { x[0] = null; },
  ]) {
    const other = structuredClone(original);
    edit(other);
    assert.throws(() => resume(original, other));
  }
  assert.equal(original[1].text, "空へ");
  assert.equal(original[1].mora[0][0], "so");
});

test("undo/redo across tracks keeps both times and the selected control", () => {
  const doc = history(original, ra);
  const second = move(original, ra, 1.6);
  assert.equal(doc.apply(original), false);
  doc.apply(second);
  doc.select(sky);
  const latest = move(second, sky, 1.5);
  doc.apply(latest);
  doc.back();
  assert.deepEqual(doc.state, {rows: second, pick: sky});
  doc.back();
  assert.deepEqual(doc.state, {rows: original, pick: ra});
  assert.equal(doc.canUndo, false);
  doc.forward();
  doc.forward();
  assert.deepEqual(doc.state, {rows: latest, pick: sky});
  doc.back();
  doc.apply(move(second, sky, 1.41));
  assert.equal(doc.canRedo, false);
});
