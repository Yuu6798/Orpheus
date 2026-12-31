import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {addMora, adopt, heldVowel, history, joinMora, move, position, readTime, removeMora, renameMora, resume, retext, section, splitMora, units} from "../../src/mv_pipeline/ui/cue_editor.mjs";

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

const LABELS = ["a", "hi", "ho", "ra", "ke", "so", "e", "n", "Q", "o", "i"];

test("split, join, rename and remove notes without touching the letters", () => {
  const split = splitMora(original, 0, 1, 0.6);
  assert.deepEqual(split[0].mora, [["hi", 0.25, 0.49], ["ra", 0.49, 0.6], ["a", 0.6, 0.8], ["ke", 0.8, 1.16]]);
  assert.deepEqual(splitMora(original, 0, 1, 5)[0].mora[1], ["ra", 0.49, 0.645]);   // outside: the middle
  assert.deepEqual(joinMora(split, 0, 1), original);
  assert.deepEqual(split[0].glyphs, original[0].glyphs);
  assert.equal(heldVowel("kyo") + heldVowel("n") + heldVowel("Q") + heldVowel("M"), "onQM");
  const renamed = renameMora(split, 0, 2, "ho", LABELS);
  assert.equal(renamed[0].mora[2][0], "ho");
  assert.throws(() => renameMora(split, 0, 2, "Ho", LABELS), /書き方/);
  const removed = removeMora(original, 0, 1);
  assert.deepEqual(removed[0].mora, [["hi", 0.25, 0.49], ["ke", 0.8, 1.16]]);
  assert.deepEqual(removeMora([{text: "あ", glyphs: [0], stop: 1, mora: [["a", 0, 1]]}], 0, 0)[0].mora, []);
  assert.throws(() => removeMora([{mora: [["a", 0, 1]]}], 0, 0), /最後/);
  assert.throws(() => joinMora(original, 0, 2), /次の音/);
  assert.throws(() => splitMora([{mora: [["a", 0, 0.01]]}], 0, 0, 0), /短/);
  assert.equal(original[0].mora.length, 3);
});

test("a new note uses the silence, or half of its neighbour, and never overlaps another row", () => {
  const rows = [{mora: [["a", 1, 1.4]]}, {text: "い", glyphs: [2], stop: 3}, {mora: [["i", 1.5, 2]]}];
  rows[1].glyphs = [1.42];
  const after = addMora(rows, 0, 0, "o");
  assert.deepEqual([after.index, after.rows[0].mora], [1, [["a", 1, 1.4], ["o", 1.4, 1.5]]]);
  const before = addMora(rows, 0, 0, "o", false);
  assert.deepEqual([before.index, before.rows[0].mora], [0, [["o", 0.6, 1], ["a", 1, 1.4]]]);
  const tight = addMora(original, 0, 1, "n");
  assert.deepEqual(tight.rows[0].mora.slice(1, 4), [["ra", 0.49, 0.645], ["n", 0.645, 0.8], ["ke", 0.8, 1.16]]);
  assert.deepEqual(addMora(rows, 1, 0, "i").rows[1].mora, [["i", 1.42, 1.5]]);
  rows[2].mora[0][1] = 1.4;
  assert.throws(() => addMora(rows, 1, 0, "i"), /場所/);
});

test("changed words keep the times, sizes and colours of the letters that stay", () => {
  const next = retext(original, 0, "ひらいて け");
  assert.deepEqual(next[0].glyphs, [0.25, 0.49, 0.593, 0.697, 0.8]);
  assert.deepEqual(next[0].size, [91, 72, 72, 72, 95]);
  assert.deepEqual(next[0].color, ["#FFDF65", "#FFFFFF", "#FFFFFF", "#FFFFFF", "#FFFFFF"]);
  assert.equal(next[0].text, "ひらいて け");
  assert.deepEqual(next[0].mora, original[0].mora);
  assert.deepEqual(retext(next, 0, "ひらけ")[0], original[0]);
  const swapped = retext(original, 0, "ひろけ")[0];
  assert.deepEqual([swapped.glyphs, swapped.size], [original[0].glyphs, original[0].size]);
  assert.deepEqual(retext(original, 0, "けひら")[0].glyphs.length, 3);
  const early = retext(original, 1, "あ空へ")[1];
  assert.deepEqual([early.glyphs, early.size], [[1.25, 1.35, 1.76], [136, 136, 72]]);
  assert.deepEqual(retext([{text: "あ", glyphs: [0], stop: 1}], 0, "いろ")[0].glyphs, [0, 0.5]);
  assert.deepEqual(units({text: "か\u3099る", glyphs: [0, 1], stop: 2, units: "grapheme"}), ["か\u3099", "る"]);
  for (const bad of ["", " ", "a\nb", "\ud800"]) assert.throws(() => retext(original, 0, bad));
  assert.throws(() => retext([{text: "12", units: "vertical", glyphs: [0], stop: 1}], 0, "1"), /縦中横/);
  assert.equal(retext([{text: "x", mora: [["a", 0, 1]]}], 0, "y")[0].text, "y");
});

test("reopen new times of a vertical line that sets two letters as one", () => {
  const rows = [{text: "12月", units: "vertical", glyphs: [0, 0.4], size: [90, 72], stop: 1}, {text: "空", glyphs: [2], stop: 3}];
  const next = move(rows, {line: 0, kind: "glyph", index: 1}, 0.6);
  assert.deepEqual(adopt(rows, next, LABELS), {rows: next, changed: 0});
  assert.deepEqual(adopt(rows, retext(next, 1, "海へ"), LABELS).changed, 1);
  for (const edit of [x => { x[0].glyphs.push(0.9); }, x => { x[0].size.pop(); }, x => { x[0].text = "1月"; }]) {
    const other = structuredClone(next);
    edit(other);
    assert.throws(() => adopt(rows, other, LABELS));
  }
});

test("reopen a structurally edited script, but not another layout or an unknown sound", () => {
  const next = retext(splitMora(original, 0, 1, 0.6), 1, "海");
  assert.throws(() => resume(original, next));
  assert.deepEqual(adopt(original, JSON.parse(JSON.stringify(next)), LABELS), {rows: next, changed: 2});
  assert.equal(adopt(original, original, LABELS).changed, 0);
  for (const edit of [
    x => x.pop(), x => { x[0].mode = "float"; }, x => { x[1].extra = 1; }, x => { x[0].mora[0][0] = "zz"; },
    x => { x[0].size.pop(); }, x => { x[1].size[0] = 1; x[1].size = 5; }, x => { x[0].glyphs.pop(); }, x => { delete x[0].glyphs; },
    x => { x[0].mora[1][1] = 0.3; }, x => { x[1].text = 5; }, x => { x[1].mora = {}; }, x => { x[0] = null; },
  ]) {
    const other = structuredClone(next);
    edit(other);
    assert.throws(() => adopt(original, other, LABELS));
  }
});
