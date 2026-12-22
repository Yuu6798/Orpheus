import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

// Exercise the same coordinate transforms as the offline editor, with no user data.
const template = readFileSync(new URL("../../tools/terpsichore/src/terpsichore/comparison.html", import.meta.url), "utf8");
const source = template.match(/<script id="landmark-coordinates">([\s\S]+?)<\/script>/);
const {referenceClick, canvasPoint} = runInNewContext(source[1] + "\n({referenceClick, canvasPoint});");

const layout = {size: [1200, 900], panel: [600, 800], top: 44, images: [[400, 700], [600, 800]]};
const pixels = [240, 420];
const rect = {left: 23, top: 87, width: 600, height: 450};

test("a clicked correction returns to its pixel on the scaled, padded canvas", () => {
  const point = referenceClick(layout, pixels, rect, 151.2, 199.7);
  assert.ok(point.every(Number.isFinite));
  const [x, y] = canvasPoint(layout, 0, pixels, point);
  assert.ok(Math.abs(x - 256.4) < .001);
  assert.ok(Math.abs(y - 225.4) < .001);
  // The same displayed sample must survive a CSV round trip.
  const saved = point.join(",").split(",").map(Number);
  assert.deepEqual(Array.from(canvasPoint(layout, 0, pixels, saved)), [x, y]);
  assert.deepEqual(Array.from(canvasPoint(layout, 1, [600, 800], [0, 0])), [600.5, 44.5]);
});

test("only the interior of the reference image accepts corrections", () => {
  for (const [x,y] of [[72, 200], [273, 200], [412, 200], [140, 133], [140, 484]]) {
    assert.equal(referenceClick(layout, pixels, rect, x, y), null);
  }
  assert.deepEqual(Array.from(referenceClick(layout, pixels, rect, 73, 134)), [0, 0]);
});

test("point edits come back only for the comparison they were made on", () => {
  const kept = runInNewContext(template.match(/<script id="kept-points">([\s\S]+?)<\/script>/)[1] + "\nkeptPoints", {JSON, Number, Date, Array, Error});
  const cells = new Map();
  const storage = {getItem: k => cells.get(k) ?? null, setItem: (k, v) => cells.set(k, v), removeItem: k => cells.delete(k)};
  const rows = [[3, "knee.L", "visible", 12.5, 40, "viewer"], [4, "knee.L", "occluded", null, null, "viewer"]];
  const first = kept(storage, "a".repeat(64), ["knee.L"], 10);
  assert.equal(first.read(), null);
  first.write(rows);
  assert.equal(JSON.stringify(first.read()), JSON.stringify(rows));
  assert.equal(kept(storage, "b".repeat(64), ["knee.L"], 10).read(), null);
  for (const bad of [[[10, "knee.L", "visible", 1, 1, "viewer"]], [[1, "hip.R", "visible", 1, 1, "viewer"]], [[1, "knee.L", "visible", null, 1, "viewer"]], "x"]) {
    first.write(bad);
    assert.throws(() => first.read(), /unreadable/);
  }
  first.clear();
  assert.equal(cells.size, 0);
});
