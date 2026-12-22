// The copy of unfinished edits in the browser: nothing is lost or replaced without a word.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {afterEach, test} from "node:test";
import {keeper, shelf} from "../../src/mv_pipeline/page_keep.mjs";

const g = /** @type {any} */ (globalThis);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

function memory(room = Infinity) {
  const cells = new Map();
  return {
    cells, room, get length() { return cells.size; }, key: i => [...cells.keys()][i] ?? null,
    getItem: k => cells.get(k) ?? null, removeItem: k => { cells.delete(k); },
    setItem(k, v) {
      const others = [...cells].filter(([name]) => name !== k).reduce((sum, [name, value]) => sum + name.length + value.length, 0);
      if (others + k.length + v.length > this.room) throw new Error("full");
      cells.set(k, v);
    },
  };
}

// One tab with a page whose edit is a single value. null means it equals the input.
function tab(storage, {adopt = undefined} = {}) {
  const listeners = {}, notices = [];
  const page = {state: null, notices, listeners};
  g.window = {addEventListener: (type, call) => { listeners[type] = call; }};
  g.window.parent = g.window;
  Object.defineProperty(g.window, "localStorage", typeof storage === "function" ? {get: storage} : {value: storage});
  page.keep = keeper({kind: "k", input: "a", read: () => page.state, notice: (text, error = false) => notices.push([text, error]),
    adopt: adopt ?? (state => { page.state = state; return true; })});
  page.edit = async value => { page.state = value; page.keep.touch(); await wait(330); };
  return page;
}
afterEach(() => { delete g.window; });

test("a write that cannot fit leaves the edits of every other version as they were", () => {
  const storage = memory();
  for (const name of ["one", "two", "three"]) shelf(storage, "k", name).write(name.repeat(30));
  shelf(storage, "k", "mine").write("before");
  const before = new Map(storage.cells);
  storage.room = 900;
  assert.throws(() => shelf(storage, "k", "mine").write("z".repeat(2000)));
  assert.deepEqual(new Map([...storage.cells].sort()), new Map([...before].sort()));

  // Also with more copies than are normally kept.
  const many = memory();
  for (let i = 0; i < 35; i++) many.setItem("orpheus-edit:k:" + i, JSON.stringify({version: 1, saved: "2026-01-" + (i + 10), state: i}));
  many.room = [...many.cells].reduce((sum, [name, value]) => sum + name.length + value.length, 0);
  assert.throws(() => shelf(many, "k", "mine").write("z".repeat(many.room)));
  assert.equal(many.length, 35);
});

test("making room reports how many other copies had to go", () => {
  const storage = memory(400);
  shelf(storage, "k", "old").write("x".repeat(120));
  assert.equal(shelf(storage, "k", "new").write("y".repeat(20)), 0);
  assert.equal(shelf(storage, "k", "new").write("y".repeat(200)), 1);
});

test("an edit that could not be kept is announced once, and again after it worked", async () => {
  const storage = memory(), page = tab(storage);
  storage.room = 10;
  await page.edit("a");
  await page.edit("b");
  assert.equal(page.notices.length, 1);
  assert.match(page.notices[0][0], /残せません/);
  assert.equal(page.notices[0][1], true);
  assert.equal(page.keep.safe, false);
  storage.room = Infinity;
  await page.edit("c");
  assert.equal(page.keep.safe, true);
  storage.room = 10;
  await page.edit("d".repeat(20));
  assert.equal(page.notices.length, 2);
});

test("a browser that blocks storage is announced at the first edit", async () => {
  const page = tab(() => { throw new Error("blocked"); });
  assert.deepEqual(page.notices, []);
  await page.edit("a");
  assert.match(page.notices[0][0], /残せません/);
});

test("a change in another tab is announced, and closing this one is no longer safe", async () => {
  const storage = memory(), page = tab(storage);
  await page.edit("mine");
  const key = [...storage.cells.keys()][0], own = storage.getItem(key);
  const heard = (name, newValue, oldValue = own) => page.listeners.storage({key: name, newValue, oldValue});
  heard("orpheus-edit:k:other", "x");
  heard(key, JSON.stringify({version: 1, saved: "later", state: "mine"}));
  assert.deepEqual(page.notices, []);
  assert.equal(page.keep.safe, true);
  storage.cells.set(key, JSON.stringify({version: 1, saved: "later", state: "theirs"}));
  heard(key, storage.getItem(key));
  assert.match(page.notices[0][0], /別のタブ/);
  assert.equal(page.keep.safe, false);
  // An edit here takes the entry back. Undoing everything in the other tab empties it.
  await page.edit("again");
  assert.equal(page.keep.safe, true);
  heard(key, null);
  assert.equal(page.notices.length, 2);
  // An unedited tab has nothing to lose, but is told as well.
  page.state = null;
  heard(key, "{broken");
  assert.equal(page.notices.length, 3);
});

for (const [name, text] of [["cut off", "{"], ["of a newer program", JSON.stringify({version: 2, state: 1})], ["not an object", "3"]]) {
  test(`a kept copy that is ${name} is announced, stays, and the page goes on`, async () => {
    const storage = memory();
    storage.setItem("orpheus-edit:k:a", text);
    const page = tab(storage);
    assert.equal(page.notices.length, 1);
    assert.match(page.notices[0][0], /読めません/);
    assert.equal(storage.getItem("orpheus-edit:k:a"), text);
    await page.edit("new");
    assert.equal(shelf(storage, "k", "a").read().state, "new");
  });
}

test("a kept copy that the page refuses is announced with the storage failing too", () => {
  const storage = memory();
  shelf(storage, "k", "a").write("bad");
  storage.removeItem = () => { throw new Error("read only"); };
  const page = tab(storage, {adopt: () => { throw new Error("別の歌詞"); }});
  assert.match(page.notices[0][0], /読めません/);
  assert.equal(typeof page.keep.touch, "function");
  const closed = tab({...memory(), getItem() { throw new Error("denied"); }});
  assert.match(closed.notices[0][0], /読めません/);
});

test("the comparison page tells unreadable points from none", () => {
  const html = readFileSync(new URL("../../tools/terpsichore/src/terpsichore/comparison.html", import.meta.url), "utf8");
  const kept = runInNewContext(html.match(/<script id="kept-points">([\s\S]+?)<\/script>/)[1] + "\nkeptPoints", {JSON, Number, Date, Array, Error});
  const storage = memory(), points = kept(storage, "a", ["knee.L"], 10);
  assert.equal(points.read(), null);
  for (const text of ["{", "3", JSON.stringify({version: 1, state: [[99, "knee.L", "visible", 1, 2, "viewer"]]})]) {
    storage.setItem(points.key, text);
    assert.throws(() => points.read());
  }
  points.write([[3, "knee.L", "visible", 1, 2, "viewer"]]);
  assert.equal(points.read().length, 1);
  assert.match(html, /addEventListener\("storage"/);
});
