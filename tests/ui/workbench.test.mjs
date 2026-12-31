import assert from "node:assert/strict";
import test from "node:test";
import {clockText, describe, filled, inTurn, takeKey} from "../../src/mv_pipeline/ui/workbench.mjs";

function store(kept = null) {
  const cells = new Map(kept ? [["orpheus-key", kept]] : []);
  return {getItem: name => cells.get(name) ?? null, setItem: (name, value) => cells.set(name, value)};
}

test("the key leaves the address and survives a reload", () => {
  const key = "k".repeat(43), moves = [], storage = store();
  const history = {replaceState: (...move) => moves.push(move)};
  assert.equal(takeKey({hash: "#key=" + key, pathname: "/"}, storage, history), key);
  assert.deepEqual(moves, [[null, "", "/"]]);
  assert.equal(takeKey({hash: "", pathname: "/"}, storage, history), key);
  assert.equal(moves.length, 1);
});

test("an address that is not a key is ignored", () => {
  for (const hash of ["", "#key=", "#key=short", "#key=" + "k".repeat(30) + "<b>", "#other=" + "k".repeat(43)]) {
    assert.equal(takeKey({hash, pathname: "/"}, store(), {replaceState() { assert.fail(); }}), "");
  }
});

test("a failure lists what to fix once, with the place", () => {
  const error = {message: "音源が見つかりません", code: "INPUT_ERROR", details: {log: "a.log"}, recovery: {
    required_inputs: [
      {reason: "音源が見つかりません", path: null, field: null},
      {reason: "WAV を選ぶ", path: "in/a.wav", field: "--audio"},
      {reason: "WAV を選ぶ", path: "in/a.wav", field: "--audio"},
      {reason: "in/b.wav を直す", path: "in/b.wav", field: null}],
    next_actions: [{description: "もう一度実行"}]}};
  assert.deepEqual(describe(error), {message: "音源が見つかりません", code: "INPUT_ERROR", log: "a.log",
    fixes: ["WAV を選ぶ　in/a.wav　--audio", "in/b.wav を直す"], steps: ["もう一度実行"]});
  assert.deepEqual(describe(null), {message: "", code: "", log: null, fixes: [], steps: []});
});

test("a form sends only what was filled in and names the missing fields", () => {
  const fields = [{name: "audio", option: "--audio", required: true}, {name: "root", required: true}, {name: "quiet"}, {name: "fps"}, {name: "gain"}];
  const given = {audio: "", root: "0/a", quiet: false, fps: null, gain: "0"};
  assert.deepEqual(filled(fields, field => given[field.name]), {values: {root: "0/a", gain: "0"}, missing: ["--audio"]});
});

test("work runs one at a time in its order, also after a failure", async () => {
  const turn = inTurn(), steps = [];
  const work = (name, ms, fails = false) => turn(async () => {
    steps.push(name);
    await new Promise(resolve => setTimeout(resolve, ms));
    steps.push(name + " done");
    if (fails) throw new Error(name);
    return name;
  });
  const [slow, bad, last] = await Promise.allSettled([work("slow", 40), work("bad", 5, true), work("last", 0)]);
  assert.deepEqual(steps, ["slow", "slow done", "bad", "bad done", "last", "last done"]);
  assert.deepEqual([slow.status, bad.status, last.status], ["fulfilled", "rejected", "fulfilled"]);
});

test("a broken time shows nothing", () => {
  assert.equal(clockText("いつか"), "");
  assert.notEqual(clockText("2026-01-02T03:04:05Z"), "");
});
