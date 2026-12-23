import {reach, timeline} from "./page_timeline.mjs";
import {keeper} from "./page_keep.mjs";

// A phrase can contain one character and several notes. Never zip the two tracks.
function second(value) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 86400) {
    throw new Error("時刻は 0〜86400 秒の数値で指定してください。");
  }
  return value;
}

function endKey(row) {
  return Object.hasOwn(row, "stop") ? "stop" : "end";
}

function validate(rows) {
  let last = 0;
  for (const [i, row] of rows.entries()) {
    for (const [, start, end] of row.mora ?? []) {
      if (second(start) < last || second(end) <= start) {
        throw new Error((i + 1) + " 行目の音が重なるか、長さがありません。前後の時刻を確認してください。");
      }
      last = end;
    }
    if (!row.glyphs) continue;
    let prior = 0;
    for (const value of row.glyphs) {
      if (second(value) < prior) throw new Error((i + 1) + " 行目の文字の順番が逆になります。");
      prior = value;
    }
    const stop = second(row[endKey(row)]);
    if (stop < prior || !stop) throw new Error((i + 1) + " 行目の文字の時刻が表示終了を越えます。");
  }
  return rows;
}

function point(rows, pick) {
  const {line, kind, index, end} = pick;
  const row = rows[line];
  if (kind === "mora") return [row.mora[index], end ? 2 : 1];
  if (kind === "stop") return [row, endKey(row)];
  return [row.glyphs, index];
}

export function readTime(rows, pick) {
  const [target, key] = point(rows, pick);
  return target[key];
}

export function move(rows, pick, value, link = true) {
  const next = structuredClone(rows);
  const [target, key] = point(next, pick);
  // Only move a shared edge. Leave real intervals of silence intact.
  if (link && pick.kind === "mora") {
    const notes = next.flatMap(row => row.mora ?? []);
    const neighbour = notes[notes.indexOf(target) + (pick.end ? 1 : -1)];
    const edge = pick.end ? 1 : 2;
    if (neighbour && neighbour[edge] === target[key]) neighbour[edge] = value;
  }
  target[key] = second(value);
  return validate(next);
}

function same(a, b) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
  const keys = Object.keys(a);
  return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length &&
    keys.every(key => Object.hasOwn(b, key) && same(a[key], b[key]));
}

// Import only timing changes. Keep the checked text, syllables and style from the original.
export function resume(original, incoming) {
  const wrong = new Error("この台本から保存した JSON を選んでください。行・文字・発音・演出を照合します。");
  if (!Array.isArray(incoming) || incoming.length !== original.length) throw wrong;
  const result = structuredClone(original);
  for (const [i, row] of result.entries()) {
    const source = incoming[i];
    if (!source || typeof source !== "object") throw wrong;
    if (row.glyphs) {
      if (!Array.isArray(source.glyphs) || source.glyphs.length !== row.glyphs.length) throw wrong;
      row.glyphs = source.glyphs.map(second);
      row[endKey(row)] = second(source[endKey(row)]);
    }
    for (const [j, note] of (row.mora ?? []).entries()) {
      const other = source.mora?.[j];
      if (!Array.isArray(other) || other.length !== 3) throw wrong;
      note[1] = second(other[1]);
      note[2] = second(other[2]);
    }
    if (!same(row, source)) throw wrong;
  }
  return validate(result);
}

// The units that take one time each. The Python side checks them again before anything is drawn.
export function units(row) {
  if (typeof row.text !== "string") return [];
  const blank = /^[\s\u001c-\u001f\u0085]+$/u;
  const parts = row.units === "grapheme" ?
    Array.from(new Intl.Segmenter("ja", {granularity: "grapheme"}).segment(row.text), part => part.segment) : [...row.text];
  return parts.filter(part => !blank.test(part));
}

function shape(row) {
  const {text, mora, glyphs, stop, end, size, color, ...style} = row;
  return {...style, glyphs: Boolean(glyphs), stop: Object.hasOwn(row, "stop")};
}

// Open a saved script whose text or notes were edited here. Layout and style must still match.
export function adopt(original, incoming, labels) {
  const wrong = new Error("この台本から保存した JSON を選んでください。行・文字・発音・演出を照合します。");
  if (!Array.isArray(incoming) || incoming.length !== original.length) throw wrong;
  const known = new Set(labels);
  let changed = 0;
  const rows = original.map((row, i) => {
    const source = incoming[i];
    if (!source || typeof source !== "object" || !same(shape(row), shape(source))) throw wrong;
    if (typeof source.text !== typeof row.text) throw wrong;
    if (row.glyphs) {
      // Unchanged text keeps its units: only the Python side knows what a vertical line sets as one.
      if (row.units === "vertical" && source.text !== row.text) throw wrong;
      const count = source.text === row.text ? row.glyphs.length : units(source).length;
      if (!Array.isArray(source.glyphs) || !count || source.glyphs.length !== count) throw wrong;
      for (const name of ["size", "color"]) {
        const value = source[name];
        if (Array.isArray(value) ? value.length !== count : !same(value, row[name])) throw wrong;
      }
    } else if (!same(source.size, row.size) || !same(source.color, row.color)) {
      throw wrong;
    }
    if (source.mora !== undefined && !Array.isArray(source.mora)) throw wrong;
    for (const note of source.mora ?? []) {
      if (!Array.isArray(note) || note.length !== 3 || !known.has(note[0])) throw wrong;
    }
    if (!source.glyphs && !source.mora?.length) throw wrong;
    const names = x => (x.mora ?? []).map(note => note[0]).join(" ");
    if (source.text !== row.text || names(source) !== names(row)) changed++;
    return structuredClone(source);
  });
  return {rows: validate(rows), changed};
}

const ms = value => Number(value.toFixed(3));

// Every note in the script, in order, with the row that owns it.
function notesOf(rows) {
  return rows.flatMap((row, line) => (row.mora ?? []).map((note, index) => ({line, index, start: note[1], end: note[2]})));
}

function edited(rows, line, change) {
  const next = structuredClone(rows);
  change(next[line], next);
  return validate(next);
}

export function renameMora(rows, line, index, label, labels) {
  if (!labels.includes(label)) throw new Error("使える音の書き方を選んでください。小文字のローマ字、撥音は n、促音は Q です。");
  return edited(rows, line, row => { row.mora[index][0] = label; });
}

export function removeMora(rows, line, index) {
  return edited(rows, line, row => {
    if (row.mora.length === 1 && !row.glyphs) throw new Error("この行には文字の時刻が無いため、最後の音は消せません。");
    row.mora.splice(index, 1);
  });
}

// A held sound is written with the vowel that keeps ringing.
export function heldVowel(label) {
  return /[aiueo]$/.test(label) ? label.at(-1) : label;
}

export function splitMora(rows, line, index, time) {
  return edited(rows, line, row => {
    const [label, start, end] = row.mora[index];
    if (end - start < 0.02) throw new Error("この音は短すぎて分けられません。");
    const at = time > start + 0.005 && time < end - 0.005 ? ms(time) : ms((start + end) / 2);
    row.mora.splice(index, 1, [label, start, at], [heldVowel(label), at, end]);
  });
}

export function joinMora(rows, line, index) {
  return edited(rows, line, row => {
    if (index + 1 >= row.mora.length) throw new Error("同じ行の次の音がありません。");
    row.mora[index][2] = row.mora[index + 1][2];
    row.mora.splice(index + 1, 1);
  });
}

// Add beside the chosen note. Use the silence there, or take half of the chosen note when there is none.
export function addMora(rows, line, index, label, after = true) {
  let added = 0;
  const next = edited(rows, line, (row, all) => {
    const notes = notesOf(all);
    if (!row.mora?.length) {
      const before = notes.filter(note => note.line < line).at(-1)?.end ?? 0;
      const following = notes.find(note => note.line > line)?.start ?? 86400;
      const start = Math.max(before, row.glyphs?.[0] ?? before);
      const end = Math.min(following, Math.max(start + 0.1, Math.min(start + 0.3, row[endKey(row)] ?? Infinity)));
      if (end - start < 0.02) throw new Error("前後の行の音が続いていて、入れる場所がありません。");
      row.mora = [[label, ms(start), ms(end)]];
      return;
    }
    const here = notes.findIndex(note => note.line === line && note.index === index);
    const {start, end} = notes[here];
    const from = after ? end : notes[here - 1]?.end ?? 0;
    const to = after ? notes[here + 1]?.start ?? 86400 : start;
    const length = Math.min(to - from, Math.max(0.08, end - start));
    let span;
    if (length >= 0.04) {
      span = after ? [from, ms(from + length)] : [ms(to - length), to];
    } else {
      if (end - start < 0.04) throw new Error("この音は短すぎて、隣に足す場所がありません。");
      const half = ms((start + end) / 2);
      span = after ? [half, end] : [start, half];
      row.mora[index][after ? 2 : 1] = half;
    }
    added = after ? index + 1 : index;
    row.mora.splice(added, 0, [label, ...span]);
  });
  return {rows: next, index: added};
}

// Change the words. Letters kept at both ends keep their times, sizes and colours.
export function retext(rows, line, text) {
  return edited(rows, line, row => {
    if (typeof text !== "string" || !text.trim() || /[\n-\r\u001c-\u001e\u0085\u2028\u2029]/.test(text)) {
      throw new Error("本文を 1 行で入力してください。");
    }
    if (/[\ud800-\udfff]/u.test(text)) throw new Error("本文の文字コードを確認してください。");
    if (!row.glyphs) {
      row.text = text;
      return;
    }
    if (row.units === "vertical") throw new Error("縦中横のある行の本文は、台本の JSON で直してください。");
    const old = units(row), fresh = units({...row, text});
    let head = 0, tail = 0;
    while (head < Math.min(old.length, fresh.length) && old[head] === fresh[head]) head++;
    while (tail < Math.min(old.length, fresh.length) - head && old.at(-1 - tail) === fresh.at(-1 - tail)) tail++;
    const removed = old.length - head - tail, added = fresh.length - head - tail;
    const until = tail ? row.glyphs[old.length - tail] : row[endKey(row)];
    const since = removed ? row.glyphs[head] : head ? row.glyphs[head - 1] : Math.max(0, until - 0.1 * added);
    const times = Array.from({length: added}, (_, i) => {
      const part = removed ? i / added : (i + 1) / (added + 1);
      return Math.min(until, Math.max(since, ms(since + (until - since) * (!removed && !head ? i / added : part))));
    });
    const fit = values => [...values.slice(0, head),
      ...Array.from({length: added}, (_, i) => values[removed ? head + Math.min(i, removed - 1) : Math.max(0, head - 1)]),
      ...values.slice(old.length - tail)];
    for (const name of ["size", "color"]) if (Array.isArray(row[name])) row[name] = fit(row[name]);
    row.glyphs = [...row.glyphs.slice(0, head), ...times, ...row.glyphs.slice(old.length - tail)];
    row.text = text;
  });
}

export function section(row) {
  let start = Infinity, end = 0;
  if (row.glyphs) {
    start = row.glyphs[0];
    end = row[endKey(row)];
  }
  if (row.mora?.length) {
    start = Math.min(start, row.mora[0][1]);
    end = Math.max(end, row.mora.at(-1)[2]);
  }
  return {start: Math.max(0, start - 0.28), end: end + 0.28};
}

export function position(row, time) {
  const notes = row.mora ?? [];
  const voice = notes.findIndex(([, a, b]) => a <= time && time < b);
  let glyph = -1;
  if (row.glyphs && time < row[endKey(row)]) {
    for (const [i, value] of row.glyphs.entries()) {
      if (value > time) break;
      glyph = i;
    }
  }
  return {voice, glyph};
}

export function history(rows, pick) {
  const undo = [], redo = [];
  let current = {rows: validate(rows), pick};
  function remember(stack, state) {
    stack.push(state);
    if (stack.length > 80) stack.shift();
  }
  return {
    get canUndo() { return undo.length > 0; },
    get canRedo() { return redo.length > 0; },
    get state() { return current; },
    select(point) { current = {...current, pick: point}; },
    apply(value) {
      if (same(current.rows, value)) return false;
      validate(value);
      remember(undo, current);
      current = {...current, rows: value};
      redo.length = 0;
      return true;
    },
    back() {
      if (undo.length) {
        remember(redo, current);
        current = undo.pop();
      }
    },
    forward() {
      if (redo.length) {
        remember(undo, current);
        current = redo.pop();
      }
    },
  };
}

// Render only from checked data. No paths or user markup enter executable code.
function mount(data) {
  /** @type {(id: string) => any} The page is checked for its ids in tests/ui/scripts.test.mjs. */
  const el = id => document.getElementById(id);
  const {audio, fps, labels} = data;
  const media = el("audio");
  const song = audio?.duration ?? 0;
  const seek = el("seek");
  const stamp = t => t.toFixed(3) + " 秒";
  const VOICE = "#73e2d0", WORD = "#ffd181";
  const first = line => ({
    line, index: 0, kind: (doc?.state.rows ?? data.rows)[line].mora?.length ? "mora" : "glyph", end: false,
  });
  let doc = null;
  doc = history(data.rows, first(0));
  // While dragging, show the moved copy. It becomes one undo step when the pointer is released.
  let draft = null;
  const rowsNow = () => draft?.rows ?? doc.state.rows;
  const rowInfo = () => rowsNow()[doc.state.pick.line];
  const editable = data.rows.map((row, i) => !row.glyphs || (row.units !== "vertical" && same(units(row), data.letters[i])));
  const letters = line => doc.state.rows[line].text === data.rows[line].text ? data.letters[line] : units(doc.state.rows[line]);
  const lineName = i => {
    const row = doc.state.rows[i];
    return (typeof row.text === "string" && row.text) || (row.mora ?? []).map(note => note[0]).join(" ");
  };
  const time = () => readTime(rowsNow(), doc.state.pick);
  let wording = "";
  const typed = {seconds: () => el("seconds").value !== String(time()), "words-edit": () => el("words-edit").value !== wording};
  const dirty = () => typed.seconds() || typed["words-edit"]();
  const last = Math.max(song, ...data.rows.map(row => section(row).end));
  const limits = () => ({start: 0, end: Math.max(last, bounds?.end ?? 0)});
  /** @type {{start: number, end: number}} */
  let bounds;
  let keep = null, shown = -1, cursor = 0, playing = false, frame = 0, sequence = 0;

  function report(message, error = false) {
    el("status").classList.toggle("problem", error);
    el("status").textContent = message;
  }

  // Never drop a value typed in another field. own names the field that this button applies.
  function guard(own = "") {
    const waiting = Object.keys(typed).find(id => id !== own && typed[id]());
    if (!waiting) return true;
    report("入力した内容を反映するか、「入力を戻す」を押してください。", true);
    el("revert").hidden = false;
    el(waiting).focus();
    return false;
  }

  const axis = timeline(el("scrub"), el("wave"), {
    audio, limits, cursor: () => cursor,
    marks() {
      const {pick} = doc.state;
      const rows = rowsNow();
      const row = rows[pick.line];
      const bars = [], pins = [], handles = [];
      rows.forEach((each, line) => {
        const dim = line !== pick.line;
        for (const [label, start, end] of each.mora ?? []) bars.push({start, end, label, tone: VOICE, dim});
        const names = letters(line);
        (each.glyphs ?? []).forEach((value, i) => pins.push({time: value, label: names[i], tone: WORD, dim}));
      });
      const add = (kind, index, end, value, tone) => handles.push({
        time: value, tone, key: [kind, index, end].join(), pick: {line: pick.line, kind, index, end},
      });
      (row.glyphs ?? []).forEach((value, i) => add("glyph", i, false, value, WORD));
      if (row.glyphs) add("stop", row.glyphs.length, false, row[endKey(row)], WORD);
      (row.mora ?? []).forEach(([, start, end], i) => {
        add("mora", i, true, end, VOICE);
        add("mora", i, false, start, VOICE);
      });
      // The selected control wins when two share a time.
      const chosen = handles.findIndex(h => h.pick.kind === pick.kind && h.pick.index === pick.index && h.pick.end === pick.end);
      if (chosen >= 0) handles.push(...handles.splice(chosen, 1));
      const other = pick.kind === "mora" ? row.glyphs ?? [] : (row.mora ?? []).flatMap(note => [note[1], note[2]]);
      return {bars, pins, handles, region: bounds, snaps: other,
        active: {time: time(), tone: pick.kind === "mora" ? VOICE : WORD}};
    },
    seek(t) {
      pause();
      seek.focus({preventScroll: true});
      place(t);
    },
    grab(handle) {
      if (!guard()) return false;
      pause();
      const {pick} = doc.state;
      if (!same(handle.pick, pick)) select(handle.pick, false);
      draft = {rows: doc.state.rows, from: doc.state.rows};
      return true;
    },
    drag(handle, wanted, good) {
      const attempt = value => move(draft.from, handle.pick, value, el("join").checked);
      const usable = value => { try { attempt(value); return true; } catch { return false; } };
      const value = reach(good, Math.min(86400, Math.max(0, wanted)), usable);
      try { draft.rows = attempt(Number(value.toFixed(6))); } catch { return good; }
      el("seconds").value = String(time());
      chips();
      return value;
    },
    drop(handle, keep) {
      const {rows} = draft;
      draft = null;
      if (keep && doc.apply(rows)) {
        render(false);
        changed();
        report("変更しました。台本を保存できます。");
      } else {
        render(false);
      }
    },
  });

  function place(t) {
    const whole = limits();
    cursor = Math.min(whole.end, Math.max(whole.start, t));
    seek.value = String(cursor);
    seek.setAttribute("aria-valuetext", stamp(cursor));
    el("time").textContent = stamp(cursor);
    const row = rowInfo();
    const {voice, glyph} = position(row, cursor);
    el("voice").textContent = voice < 0 ? "—" : row.mora[voice][0];
    el("glyph").textContent = glyph < 0 ? "—" : letters(doc.state.pick.line).slice(0, glyph + 1).join("");
    for (const [i, chip] of Array.from(el("notes").children).entries()) chip.classList.toggle("now", i === voice);
    for (const [i, chip] of Array.from(el("words").children).entries()) chip.classList.toggle("now", i === glyph);
    axis.follow(cursor);
  }

  function pause() {
    sequence++;
    playing = false;
    media.pause();
    cancelAnimationFrame(frame);
    el("play").textContent = "再生";
  }

  async function play(t) {
    pause();
    if (!audio || bounds.start >= song) return;
    const id = sequence;
    playing = true;
    media.currentTime = t >= Math.min(song, bounds.end) ? bounds.start : t;
    media.playbackRate = Number(el("rate").value);
    el("play").textContent = "一時停止";
    try {
      await media.play();
      if (id !== sequence) return;
      tick();
    } catch {
      if (id !== sequence) return;
      pause();
      report("音声を開けません。edit.html と audio.wav を同じ場所に置いてください。", true);
    }
  }

  function tick() {
    if (!playing) return;
    if (media.ended || media.currentTime >= bounds.end) {
      if (el("loop").checked) {
        play(bounds.start);
        return;
      }
      pause();
    }
    place(media.currentTime);
    if (playing) frame = requestAnimationFrame(tick);
  }

  function chip(group, label, detail, kind, index) {
    const {pick} = doc.state;
    const button = document.createElement("button");
    const selected = kind === pick.kind && index === pick.index;
    button.className = "chip";
    button.append(document.createTextNode(label));
    const text = document.createElement("small");
    text.textContent = detail;
    button.append(text);
    button.setAttribute("aria-pressed", String(selected));
    button.onclick = () => {
      if (!guard()) return;
      select({line: pick.line, kind, index, end: false});
      el(group).children[index].focus({preventScroll: true});
    };
    el(group).append(button);
  }

  function chips() {
    const {line} = doc.state.pick;
    const row = rowInfo(), names = letters(line);
    el("notes").replaceChildren();
    el("words").replaceChildren();
    row.mora?.forEach(([label, start, stop], i) => {
      chip("notes", label, start.toFixed(3) + " – " + stop.toFixed(3), "mora", i);
    });
    row.glyphs?.forEach((v, i) => chip("words", names[i], stamp(v), "glyph", i));
    if (row.glyphs) chip("words", "表示終了", stamp(row[endKey(row)]), "stop", row.glyphs.length);
  }

  function names() {
    const list = el("lines");
    list.replaceChildren();
    doc.state.rows.forEach((_, i) => list.add(new Option((i + 1) + " / " + data.rows.length + "　" + lineName(i), String(i))));
  }

  function render(jump = true) {
    const {pick} = doc.state;
    const {kind, index, line, end} = pick;
    const row = rowInfo();
    bounds = section(row);
    seek.min = "0";
    seek.max = String(limits().end);
    el("prev").disabled = line === 0;
    el("next").disabled = line === data.rows.length - 1;
    names();
    el("lines").value = String(line);
    el("phrase").textContent = lineName(line);
    el("from").textContent = stamp(bounds.start);
    el("to").textContent = stamp(bounds.end);
    const noSound = bounds.start >= song;
    el("short").hidden = !audio || Math.max(row.mora?.at(-1)?.[2] ?? 0, row.glyphs?.at(-1) ?? 0) <= song;
    el("play").disabled = el("replay").disabled = noSound;
    el("wordGroup").hidden = !row.glyphs;
    chips();
    const note = kind === "mora";
    el("edges").hidden = el("joinLabel").hidden = el("noteTools").hidden = !note;
    el("noNotes").hidden = Boolean(row.mora?.length);
    el("start").setAttribute("aria-pressed", String(!end));
    el("end").setAttribute("aria-pressed", String(end));
    el("selected").className = note ? "vo" : "wo";
    el("selected").textContent = kind === "stop" ? "表示終了" : kind === "glyph" ?
      "文字　" + letters(line)[index] : "発音　" + row.mora[index][0] + (end ? " の終了" : " の開始");
    if (note) el("label").value = row.mora[index][0];
    el("fuse").disabled = !note || index + 1 >= row.mora.length;
    el("drop").disabled = !note || (row.mora.length === 1 && !row.glyphs);
    el("words-edit").value = typeof row.text === "string" ? row.text : "";
    wording = el("words-edit").value;      // the field drops line breaks
    el("words-edit").disabled = el("reword").disabled = !editable[line] || typeof row.text !== "string";
    el("fixedText").hidden = editable[line];
    el("seconds").value = String(time());
    el("revert").hidden = true;
    el("undo").disabled = !doc.canUndo;
    el("redo").disabled = !doc.canRedo;
    if (shown !== line) axis.show(bounds);
    keep?.where(bounds.start, bounds.end);
    shown = line;
    place(jump ? time() : cursor);
    axis.draw();
  }

  function select(pick, jump = true) {
    pause();
    doc.select(pick);
    render(jump);
    report("");
  }

  // The kept copy is the whole script, or nothing when it equals the input.
  keep = keeper({
    kind: "cue-editor", input: data.input, notice: report,
    read: () => same(doc.state.rows, data.rows) ? null : doc.state.rows,
    adopt(state) {
      const {rows} = adopt(data.rows, state, labels);
      pause();
      const applied = doc.apply(rows);
      doc.select(first(Math.min(doc.state.pick.line, rows.length - 1)));
      render();
      return applied;
    },
  });
  const changed = () => keep.touch();

  function edit(work, message = "変更しました。台本を保存できます。") {
    pause();
    try {
      const result = work(doc.state.rows, doc.state.pick);
      const {rows, pick} = Array.isArray(result) ? {rows: result, pick: doc.state.pick} : result;
      const ok = doc.apply(rows);
      if (ok) doc.select(pick);
      render();
      if (ok) changed();
      report(ok ? message : "同じ内容です。");
    } catch (e) {
      report(e.message, true);
    }
  }

  const change = value => edit((rows, pick) => move(rows, pick, value, el("join").checked));

  function line(i) {
    if (guard()) select(first(i));
    else el("lines").value = String(doc.state.pick.line);
  }

  function step(direction) {
    if (guard()) change(Number((time() + direction / fps).toFixed(9)));
  }

  const note = index => ({line: doc.state.pick.line, kind: "mora", index, end: false});
  const wanted = () => el("label").value.trim();

  function known() {
    if (!labels.includes(wanted())) throw new Error("使える音の書き方を選んでください。小文字のローマ字、撥音は n、促音は Q です。");
    return wanted();
  }

  function add(after) {
    if (!guard()) return;
    edit((rows, pick) => {
      const {rows: next, index} = addMora(rows, pick.line, pick.index, known(), after);
      return {rows: next, pick: note(index)};
    }, "音を足しました。時刻を確かめてください。");
  }

  el("fps").textContent = fps + " fps";
  el("transport").hidden = !audio;
  el("noaudio").hidden = Boolean(audio);
  if (audio) media.src = "audio.wav";
  for (const label of labels) el("labels").append(new Option(label, label));
  el("lines").onchange = () => line(Number(el("lines").value));
  el("prev").onclick = () => line(doc.state.pick.line - 1);
  el("next").onclick = () => line(doc.state.pick.line + 1);
  el("start").onclick = () => { if (guard()) select({...doc.state.pick, end: false}); };
  el("end").onclick = () => { if (guard()) select({...doc.state.pick, end: true}); };
  el("rename").onclick = () => {
    if (guard()) edit((rows, pick) => renameMora(rows, pick.line, pick.index, wanted(), labels));
  };
  el("label").onkeydown = e => { if (e.key === "Enter") el("rename").click(); };
  el("split").onclick = () => {
    if (guard()) edit((rows, pick) => ({rows: splitMora(rows, pick.line, pick.index, cursor), pick: note(pick.index + 1)}),
      "試聴位置で音を分けました。後ろの音の書き方を確かめてください。");
  };
  el("fuse").onclick = () => {
    if (guard()) edit((rows, pick) => ({rows: joinMora(rows, pick.line, pick.index), pick: note(pick.index)}), "次の音とつなぎました。");
  };
  el("addAfter").onclick = () => add(true);
  el("addBefore").onclick = () => add(false);
  el("drop").onclick = () => {
    if (!guard()) return;
    edit((rows, pick) => {
      const next = removeMora(rows, pick.line, pick.index);
      const left = next[pick.line].mora.length;
      return {rows: next, pick: left ? note(Math.min(pick.index, left - 1)) : {line: pick.line, kind: "glyph", index: 0, end: false}};
    }, "音を消しました。その間は口を閉じます。");
  };
  el("firstNote").onclick = () => {
    if (guard()) edit((rows, pick) => ({rows: addMora(rows, pick.line, 0, "a").rows, pick: note(0)}), "音を足しました。書き方と時刻を直してください。");
  };
  el("reword").onclick = () => guard("words-edit") && edit((rows, pick) => {
    const next = retext(rows, pick.line, el("words-edit").value);
    const count = next[pick.line].glyphs?.length ?? 0;
    const {kind, index} = pick;
    return {rows: next, pick: kind === "mora" ? pick : kind === "stop" ? {...pick, index: count} : {...pick, index: Math.min(index, count - 1)}};
  }, "本文を変えました。新しい文字の時刻を確かめてください。");
  el("words-edit").onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing) el("reword").click();
    if (e.key === "Escape") el("revert").click();
  };
  const back = () => {
    if (!guard()) return;
    pause();
    doc.back();
    render();
    changed();
    report("元に戻しました。");
  };
  const forward = () => {
    if (!guard()) return;
    pause();
    doc.forward();
    render();
    changed();
    report("やり直しました。");
  };
  el("undo").onclick = back;
  el("redo").onclick = forward;
  document.addEventListener("keydown", e => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey || /** @type {Element} */ (e.target).matches("input:not([type=range]):not([type=checkbox])")) return;
    const redo = e.code === "KeyY" || (e.code === "KeyZ" && e.shiftKey);
    if (!redo && e.code !== "KeyZ") return;
    e.preventDefault();
    if (axis.busy) return;            // the drag ends first
    if (redo ? doc.canRedo : doc.canUndo) (redo ? forward : back)();
  });
  el("set").onclick = () => { if (guard("seconds")) change(el("seconds").valueAsNumber); };
  el("seconds").oninput = el("words-edit").oninput = () => { el("revert").hidden = !dirty(); };
  el("revert").onclick = () => {
    el("seconds").value = String(time());
    el("words-edit").value = wording;
    el("revert").hidden = true;
    report("入力を戻しました。");
  };
  el("seconds").onkeydown = e => {
    if (e.key === "Enter") el("set").click();
    if (e.key === "Escape") el("revert").click();
  };
  el("earlier").onclick = () => step(-1);
  el("later").onclick = () => step(1);
  el("stamp").onclick = () => { if (guard()) change(Number(cursor.toFixed(6))); };
  el("play").onclick = () => playing ? pause() : play(cursor);
  el("replay").onclick = () => play(bounds.start);
  el("rate").onchange = () => { media.playbackRate = Number(el("rate").value); };
  el("zoomIn").onclick = () => axis.zoom(0.5);
  el("zoomOut").onclick = () => axis.zoom(2);
  el("zoomLine").onclick = () => axis.show(bounds);
  el("zoomAll").onclick = () => axis.show(limits());
  seek.oninput = () => {
    pause();
    place(seek.valueAsNumber);
  };
  seek.onkeydown = e => {
    // A range input steps through the whole song. Move by one frame instead.
    const move_by = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10}[e.key];
    if (!move_by || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    pause();
    place(cursor + move_by / fps);
  };
  el("open").onclick = () => { if (guard()) el("file").click(); };
  el("file").onchange = async e => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    pause();
    const before = doc.state;
    try {
      const incoming = JSON.parse(await file.text());
      let rows;
      try {
        rows = resume(data.rows, incoming);
      } catch {
        const found = adopt(data.rows, incoming, labels);
        if (!window.confirm(found.changed + " 行の本文か発音の並びが、元の台本と違います。この編集を開きますか？")) return;
        rows = found.rows;
      }
      if (doc.state !== before || dirty()) throw new Error("編集中です。もう一度開いてください。");
      doc.apply(rows);
      doc.select(first(doc.state.pick.line));
      render();
      changed();
      report("保存した時刻を開きました。");
    } catch (e) {
      report(e instanceof SyntaxError ? "JSON を読み取れません。" : e.message, true);
    }
  };
  el("save").onclick = async () => {
    if (!guard()) return;
    const text = JSON.stringify(doc.state.rows, null, 2) + "\n";
    const {message, error} = await keep.save("cues.edited.json", text, "ダウンロード先で台本を確認してください。");
    report(message, error);
  };
  window.addEventListener("beforeunload", e => {
    if (dirty() || !keep.safe) {
      e.preventDefault();
      e.returnValue = true;
    }
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  if (!doc.canUndo) render();
  keep.where(bounds.start, bounds.end);
}

if (typeof document !== "undefined") {
  mount(JSON.parse(document.getElementById("model").textContent));
}
