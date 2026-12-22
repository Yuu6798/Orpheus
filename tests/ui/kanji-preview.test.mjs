import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

// Run just the pure preview from the template. No user data or browser API is evaluated.
const template = readFileSync(new URL("../../src/mv_pipeline/story/kanji.html", import.meta.url), "utf8");
const source = template.match(/<script id="quote-check">([\s\S]+?)<\/script>/);
const preview = runInNewContext(source[1] + "\nquoteReview;");

function evaluate({text = "あめの音がする", next = "雨の音がする", other = "虹が出る",
  quote = "あめの音", second = [], at = 0, end = 2, word = "雨", ids = ["x"]} = {}) {
  const lines = [{id: "x", text}, {id: "y", text: other}];
  const quotes = [{panel: "p", quote, lines: ids}, ...second];
  return preview({lines, quotes}, new Map([["x", [{id: "c", start: at, end}]]]),
    new Map([["c", word]]), new Map([["x", next], ["y", other]]));
}

test("a quoted lyric has exactly one original and updated target", () => {
  const [safe] = evaluate();
  assert.equal(safe.next, "雨の音");
  assert.equal(safe.reason, undefined);
  assert.equal(evaluate({quote: "音がする"}).length, 0);
  assert.equal(evaluate({text: "🎶あめの音", next: "🎶雨の音", at: 1, end: 3})[0].next, "雨の音");
});

test("multiple possible lines after a change must not show a usable replacement", () => {
  for (const other of ["雨の音も聞こえる", "雨　の、音"]) {
    const [unsafe] = evaluate({other});
    assert.equal(unsafe.next, undefined);
    assert.match(unsafe.reason, /複数.*x・y/);
  }
});

test("incomplete spans, ambiguous sources, short targets and cross-panel owners are deferred", () => {
  for (const options of [
    {quote: "めの音"},
    {quote: "あめ"},
    {ids: ["x", "y"], other: "あめの音がした"},
    {second: [{quote: "音がする", panel: "another", lines: ["x"]}]},
    {second: [{quote: "雨の音", panel: "p", lines: []}]},
    {second: [{quote: "あめ、の音", panel: "p", lines: ["x"]}]},
    {text: "あめの音、あめの音", next: "雨の音、雨の音"},
    {text: "あめの音、雨の音", next: "雨の音、雨の音"},
    {next: "「雨」の音がする", word: "「雨」"},
  ]) {
    const [unsafe] = evaluate(options);
    assert.equal(unsafe?.next, undefined);
    assert.ok(unsafe?.reason);
  }
});

test("non-overlapping edits use original code point offsets and keep both quotes in the same panel", () => {
  const lines = [{id: "x", text: "あめとほし、やまの音"}];
  const quotes = ["あめとほし", "やまの音"].map(quote => ({panel: "p", quote, lines: ["x"]}));
  const changes = [{id: "1", start: 0, end: 2}, {id: "3", start: 6, end: 8}, {id: "2", start: 3, end: 5}];
  const selected = new Map([["1","雨"], ["2","星"], ["3","山"]]);
  const out = preview({lines, quotes}, new Map([["x", changes]]), selected, new Map([["x","雨と星、山の音"]]));
  assert.deepEqual(Array.from(out, x => x.next), ["雨と星", "山の音"]);
  assert.equal(preview({lines, quotes}, new Map(), new Map(), new Map()).length, 0);
});

test("nested quotes can share a prefix when the replacement targets remain distinct", () => {
  const lines = [{id: "x", text: "あめの音"}];
  const quotes = ["あめの", "あめの音"].map(quote => ({panel: "p", quote, lines: ["x"]}));
  const output = preview({lines, quotes}, new Map([["x", [{id: "a", start: 0, end: 2}]]]),
    new Map([["a", "雨"]]), new Map([["x", "雨の音"]]));
  assert.deepEqual(Array.from(output, v => v.next), ["雨の", "雨の音"]);
  const identical = preview({lines, quotes}, new Map([["x", [
    {id: "a", start: 0, end: 2}, {id: "b", start: 3, end: 4},
  ]]]), new Map([["a", "雨"], ["b", "！"]]), new Map([["x", "雨の！"]]));
  assert.ok(identical.every(item => !item.next && item.reason.includes("重なります")));
});
